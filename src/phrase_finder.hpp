// ============================================================================
//  Suffix-Based Repeated Phrase Finder  (DSA II - Case Study 75)
//
//  Problem: given a text T (n bytes) and a minimum length L >= 1, report every
//  repeated phrase of length >= L.
//
//  Output model ("maximal repeats"):
//    A substring w is reported iff
//      (1) |w| >= L
//      (2) w occurs at least twice in T (overlapping occurrences allowed)
//      (3) w is right-maximal: NOT every occurrence of w is followed by the
//          same character (an occurrence that touches the end of T counts as
//          "followed by nothing", which differs from every character), and
//      (4) w is left-maximal: NOT every occurrence is preceded by the same
//          character (an occurrence at position 0 counts as "preceded by
//          nothing").
//    Each reported phrase is a Repeat {length, count, pos} where
//      count = number of (overlapping) occurrences,
//      pos   = leftmost starting position (identifies w uniquely).
//    Condition (4) can be switched off (Mode::RightMaximal) to get the raw
//    LCP-interval output.
//
//  Why maximal repeats?  Listing *every* repeated substring can be Theta(n^2)
//  items (e.g. "aaaa...a").  Right-maximal repeats are at most n-1 items and
//  correspond 1:1 to LCP-intervals of the suffix array, but they still list
//  every suffix of a repeated phrase ("the cat ", "he cat ", "e cat ", ...).
//  Maximal repeats keep only the phrase that cannot be extended on either side
//  without losing an occurrence, which is what a reader means by "a repeated
//  phrase".  Every repeated substring is contained in some maximal repeat.
//
//  Approaches implemented
//    A. Baseline: naive substring counting (hash map per length k = L, L+1, ...)
//    B. Suffix array by plain comparison sort  (O(n^2 log n) worst case) + Kasai LCP
//    C. Suffix array by prefix doubling + radix sort (O(n log n)) + Kasai LCP
//  B and C share the LCP + interval-extraction code; they differ only in how
//  the suffix array is built ("construction-method dependence").
// ============================================================================
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pf {

// ---------------------------------------------------------------- output type
struct Repeat {
    int length;  // |w|
    int count;   // overlapping occurrences of w
    int pos;     // leftmost occurrence of w

    bool operator==(const Repeat& o) const {
        return length == o.length && count == o.count && pos == o.pos;
    }
};

// Canonical order so that different approaches can be compared with ==.
// Longest first, then most frequent, then leftmost.
inline bool canonicalLess(const Repeat& a, const Repeat& b) {
    if (a.length != b.length) return a.length > b.length;
    if (a.count != b.count) return a.count > b.count;
    return a.pos < b.pos;
}

inline void canonicalSort(std::vector<Repeat>& r) {
    std::sort(r.begin(), r.end(), canonicalLess);
}

// Small statistics block filled by the builders (diagnostics for the report).
enum class Mode { Maximal, RightMaximal };

struct BuildStats {
    long long rounds = 0;         // doubling rounds (approach C)
    long long comparisons = 0;    // suffix comparisons (approach B)
    long long levels = 0;         // lengths enumerated (approach A)
    long long hashedChars = 0;    // characters hashed (approach A)
    long long peakMapEntries = 0; // largest hash map size (approach A)
};

// ============================================================================
//  Suffix array construction
// ============================================================================

// B. Naive: sort the n suffix start positions with a direct suffix comparison.
//    Each comparison costs O(n) in the worst case -> O(n^2 log n) worst case,
//    but on low-repetition text comparisons stop early (~O(log n) chars).
inline std::vector<int> buildSuffixArrayNaive(const std::string& T, BuildStats* st = nullptr) {
    const int n = static_cast<int>(T.size());
    std::vector<int> sa(n);
    for (int i = 0; i < n; ++i) sa[i] = i;
    const std::string_view v(T);
    long long cmp = 0;
    std::sort(sa.begin(), sa.end(), [&](int a, int b) {
        ++cmp;
        // string_view comparison = unsigned byte-wise lexicographic order
        return v.substr(a) < v.substr(b);
    });
    if (st) st->comparisons = cmp;
    return sa;
}

// C. Prefix doubling (Manber-Myers style) with two-pass counting (radix) sort.
//    After round k, suffixes are sorted by their first 2^k characters and
//    rank[i] is the class of T[i .. i+2^k).  Each round is O(n), and at most
//    ceil(log2 n) rounds are needed -> O(n log n) time, O(n) extra memory.
inline std::vector<int> buildSuffixArrayDoubling(const std::string& T, BuildStats* st = nullptr) {
    const int n = static_cast<int>(T.size());
    std::vector<int> sa(n), rank(n), tmp(n);
    if (n == 0) return sa;

    // Round 0: counting sort by the first character (alphabet = 256 bytes).
    {
        std::vector<int> cnt(256, 0);
        for (int i = 0; i < n; ++i) ++cnt[static_cast<unsigned char>(T[i])];
        for (int c = 1; c < 256; ++c) cnt[c] += cnt[c - 1];
        for (int i = n - 1; i >= 0; --i) sa[--cnt[static_cast<unsigned char>(T[i])]] = i;
        rank[sa[0]] = 0;
        int classes = 1;
        for (int i = 1; i < n; ++i) {
            if (T[sa[i]] != T[sa[i - 1]]) ++classes;
            rank[sa[i]] = classes - 1;
        }
        if (classes == n) return sa;  // all characters distinct
    }

    std::vector<int> cnt(n), newRank(n);
    long long rounds = 0;
    for (int k = 1; k < n; k <<= 1) {
        ++rounds;
        // Pass 1 (second key = rank[i+k]): suffixes with i+k >= n have an
        // empty second half, so they come first; the rest follow in the
        // order of their second half, which is sa[] shifted left by k.
        int p = 0;
        for (int i = n - k; i < n; ++i) tmp[p++] = i;
        for (int j = 0; j < n; ++j)
            if (sa[j] >= k) tmp[p++] = sa[j] - k;

        // Pass 2 (first key = rank[i]): stable counting sort.
        std::fill(cnt.begin(), cnt.end(), 0);
        for (int i = 0; i < n; ++i) ++cnt[rank[i]];
        for (int c = 1; c < n; ++c) cnt[c] += cnt[c - 1];
        for (int i = n - 1; i >= 0; --i) sa[--cnt[rank[tmp[i]]]] = tmp[i];

        // Re-rank: equal iff both halves have equal ranks.
        newRank[sa[0]] = 0;
        int classes = 1;
        for (int i = 1; i < n; ++i) {
            const int a = sa[i - 1], b = sa[i];
            const int ra2 = (a + k < n) ? rank[a + k] : -1;
            const int rb2 = (b + k < n) ? rank[b + k] : -1;
            if (rank[a] != rank[b] || ra2 != rb2) ++classes;
            newRank[b] = classes - 1;
        }
        rank.swap(newRank);
        if (classes == n) break;  // all suffixes distinguished
    }
    if (st) st->rounds = rounds;
    return sa;
}

// ============================================================================
//  LCP array (Kasai et al., O(n))
//    lcp[i] = length of the longest common prefix of suffixes sa[i-1], sa[i]
//    for i >= 1; lcp[0] = 0.
//  Key fact: if suffix i shares h characters with its predecessor in sa, then
//  suffix i+1 shares at least h-1 with its own predecessor, so h decreases by
//  at most 1 per step and the total work is O(n).
// ============================================================================
inline std::vector<int> buildLCP(const std::string& T, const std::vector<int>& sa) {
    const int n = static_cast<int>(T.size());
    std::vector<int> lcp(n, 0), rank(n);
    for (int i = 0; i < n; ++i) rank[sa[i]] = i;
    int h = 0;
    for (int i = 0; i < n; ++i) {
        if (rank[i] > 0) {
            const int j = sa[rank[i] - 1];
            while (i + h < n && j + h < n && T[i + h] == T[j + h]) ++h;
            lcp[rank[i]] = h;
            if (h > 0) --h;
        } else {
            h = 0;
        }
    }
    return lcp;
}

// ============================================================================
//  Repeated phrases from SA + LCP: bottom-up traversal of LCP-intervals.
//  An lcp-interval [lb, rb] with value h means: the suffixes sa[lb..rb] share
//  exactly h leading characters, and no larger range does.  That shared prefix
//  w (|w| = h) occurs exactly rb-lb+1 times and is right-maximal.  A stack
//  discovers every interval in one left-to-right pass: O(n) time and space.
//
//  Two summaries are propagated from child to parent interval in O(1):
//    minPos - leftmost occurrence (min of sa over the interval)
//    left   - the single character preceding every occurrence, or DIVERSE if
//             two occurrences have different preceding characters (or one
//             starts at position 0).  left == DIVERSE <=> w is left-maximal.
// ============================================================================
inline std::vector<Repeat> repeatsFromLCP(const std::string& T, const std::vector<int>& sa,
                                          const std::vector<int>& lcp, int minLen,
                                          Mode mode = Mode::Maximal) {
    std::vector<Repeat> out;
    const int n = static_cast<int>(sa.size());
    if (n < 2) return out;
    if (minLen < 1) minLen = 1;

    constexpr int DIVERSE = -1;
    auto leftOf = [&](int s) {  // preceding character of suffix s, as 0..255
        return s > 0 ? static_cast<int>(static_cast<unsigned char>(T[s - 1])) : DIVERSE;
    };
    auto merge = [](int a, int b) { return (a == b) ? a : DIVERSE; };

    struct Frame { int h, lb, minPos, left; };
    std::vector<Frame> st;
    st.push_back({0, 0, sa[0], leftOf(sa[0])});

    for (int i = 1; i <= n; ++i) {
        const int cur = (i < n) ? lcp[i] : 0;   // sentinel 0 closes all open intervals
        int lb = i - 1;
        int m = sa[i - 1];                      // summary of leaf i-1 ...
        int lft = leftOf(sa[i - 1]);            // ... or of the child just closed
        while (cur < st.back().h) {
            Frame top = st.back();
            st.pop_back();
            top.minPos = std::min(top.minPos, m);
            top.left = merge(top.left, lft);
            if (top.h >= minLen && (mode == Mode::RightMaximal || top.left == DIVERSE))
                out.push_back({top.h, (i - 1) - top.lb + 1, top.minPos});
            lb = top.lb;
            m = top.minPos;
            lft = top.left;
        }
        if (cur > st.back().h) {
            st.push_back({cur, lb, m, lft});
        } else {
            st.back().minPos = std::min(st.back().minPos, m);
            st.back().left = merge(st.back().left, lft);
        }
    }
    canonicalSort(out);
    return out;
}

// ============================================================================
//  A. Baseline: naive substring counting
//    For k = L, L+1, ...: put every length-k substring in a hash map
//    (string_view -> {count, first position}).  For a repeated w of length k
//    with first occurrence p (looked up in the length-(k+1) map):
//      right-maximal <=> p+k == n, or count(w + T[p+k]) < count(w)
//      left-maximal  <=> p == 0,   or count(T[p-1] + w) < count(w)
//    (an extension that keeps every occurrence would have the same count).
//    Stop as soon as no substring of length k repeats (then none longer can).
//    Time: O(n * k) per level, i.e. O(n * Lmax^2) overall where Lmax is the
//    longest repeat; on "aaaa...a" Lmax = n-1, giving Theta(n^3).
// ============================================================================
inline std::vector<Repeat> baselineRepeats(const std::string& T, int minLen, BuildStats* st = nullptr,
                                           Mode mode = Mode::Maximal) {
    std::vector<Repeat> out;
    const int n = static_cast<int>(T.size());
    if (minLen < 1) minLen = 1;
    if (minLen >= n) return out;  // a repeat needs length <= n-1

    struct Info { int count = 0; int first = 0; };
    using Map = std::unordered_map<std::string_view, Info>;
    const std::string_view v(T);

    long long hashed = 0, levels = 0, peak = 0;
    auto buildLevel = [&](int k) {
        Map m;
        m.reserve(static_cast<size_t>(n - k + 1));
        for (int p = 0; p + k <= n; ++p) {
            Info& e = m[v.substr(p, k)];
            if (e.count == 0) e.first = p;
            ++e.count;
        }
        hashed += static_cast<long long>(n - k + 1) * k;
        peak = std::max<long long>(peak, static_cast<long long>(m.size()));
        ++levels;
        return m;
    };

    int k = minLen;
    Map cur = buildLevel(k);
    while (true) {
        bool anyRepeat = false;
        for (const auto& kv : cur)
            if (kv.second.count >= 2) { anyRepeat = true; break; }
        if (!anyRepeat) break;

        Map next;
        if (k + 1 <= n - 1) next = buildLevel(k + 1);  // length n cannot repeat
        auto countOf = [&](int p, int len) {
            auto it = next.find(v.substr(p, len));
            return (it == next.end()) ? 0 : it->second.count;
        };
        for (const auto& kv : cur) {
            const Info& w = kv.second;
            if (w.count < 2) continue;
            const bool rightMaximal = (w.first + k == n) || countOf(w.first, k + 1) < w.count;
            const bool leftMaximal = (w.first == 0) || countOf(w.first - 1, k + 1) < w.count;
            if (rightMaximal && (mode == Mode::RightMaximal || leftMaximal))
                out.push_back({k, w.count, w.first});
        }
        if (k + 1 > n - 1) break;
        cur.swap(next);
        ++k;
    }
    if (st) { st->hashedChars = hashed; st->levels = levels; st->peakMapEntries = peak; }
    canonicalSort(out);
    return out;
}

// ============================================================================
//  Index object: build once, then answer many queries.
// ============================================================================
enum class SAMethod { Naive, Doubling };

class SuffixIndex {
public:
    SuffixIndex(std::string text, SAMethod method = SAMethod::Doubling)
        : T_(std::move(text)) {
        sa_ = (method == SAMethod::Naive) ? buildSuffixArrayNaive(T_, &stats_)
                                          : buildSuffixArrayDoubling(T_, &stats_);
        lcp_ = buildLCP(T_, sa_);
    }

    const std::string& text() const { return T_; }
    const std::vector<int>& sa() const { return sa_; }
    const std::vector<int>& lcp() const { return lcp_; }
    const BuildStats& stats() const { return stats_; }

    // Bytes held by the index itself (text + SA + LCP).
    size_t indexBytes() const {
        return T_.capacity() + sa_.capacity() * sizeof(int) + lcp_.capacity() * sizeof(int);
    }

    std::vector<Repeat> repeats(int minLen, Mode mode = Mode::Maximal) const {
        return repeatsFromLCP(T_, sa_, lcp_, minLen, mode);
    }

    // Range [lo, hi) of suffix-array slots whose suffix starts with P.
    // Two binary searches, each comparing at most |P| characters: O(|P| log n).
    std::pair<int, int> range(std::string_view P) const {
        const int n = static_cast<int>(sa_.size());
        if (P.empty()) return {0, n};
        const std::string_view v(T_);
        auto prefixCmp = [&](int s) {  // compare first |P| chars of suffix s with P
            return v.substr(s, P.size()).compare(P);
        };
        int lo = 0, hi = n;
        while (lo < hi) {  // first suffix whose |P|-prefix >= P
            int mid = lo + (hi - lo) / 2;
            if (prefixCmp(sa_[mid]) < 0) lo = mid + 1; else hi = mid;
        }
        int first = lo;
        hi = n;
        while (lo < hi) {  // first suffix whose |P|-prefix > P
            int mid = lo + (hi - lo) / 2;
            if (prefixCmp(sa_[mid]) <= 0) lo = mid + 1; else hi = mid;
        }
        return {first, lo};
    }

    // Overlapping occurrence count of P.
    int count(std::string_view P) const {
        auto r = range(P);
        return r.second - r.first;
    }

    // All starting positions of P, sorted ascending.
    std::vector<int> positions(std::string_view P) const {
        auto r = range(P);
        std::vector<int> pos(sa_.begin() + r.first, sa_.begin() + r.second);
        std::sort(pos.begin(), pos.end());
        return pos;
    }

private:
    std::string T_;
    std::vector<int> sa_, lcp_;
    BuildStats stats_;
};

// ============================================================================
//  Baseline query and helpers
// ============================================================================

// Naive overlapping count: try every start position. O(n * |P|) worst case.
inline int naiveCount(const std::string& T, std::string_view P) {
    if (P.empty()) return static_cast<int>(T.size());
    int c = 0;
    size_t p = T.find(P);
    while (p != std::string::npos) {
        ++c;
        p = T.find(P, p + 1);  // +1 (not +|P|) so overlapping matches count
    }
    return c;
}

// Non-overlapping count from sorted positions (greedy leftmost-first is optimal).
inline int nonOverlappingCount(const std::vector<int>& sortedPos, int len) {
    int c = 0;
    long long nextFree = -1;
    for (int p : sortedPos) {
        if (p >= nextFree) { ++c; nextFree = static_cast<long long>(p) + len; }
    }
    return c;
}

}  // namespace pf
