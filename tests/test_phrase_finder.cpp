// ============================================================================
//  Tests for the repeated phrase finder.
//   1. Hand-worked examples (expected answers derived manually, see docs).
//   2. Boundary / edge cases (empty, single char, L > n, L = n-1, ...).
//   3. Adversarial inputs (all-equal, periodic, Fibonacci, NUL and high bytes).
//   4. Randomised cross-validation of all three approaches against an
//      independent brute-force oracle (definition-level, O(n^4)).
//   5. Query correctness (SA binary search vs naive scan), overlap counting.
// ============================================================================
#include "../src/phrase_finder.hpp"

#include <cstdio>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <sstream>

using namespace std;
using pf::Repeat;

static int g_pass = 0, g_fail = 0;

#define CHECK(cond, msg)                                                         \
    do {                                                                         \
        if (cond) { ++g_pass; }                                                  \
        else { ++g_fail; cerr << "  FAIL: " << msg << "  [" #cond "]\n"; }       \
    } while (0)

static string show(const vector<Repeat>& r) {
    ostringstream s;
    s << "{";
    for (size_t i = 0; i < r.size(); ++i)
        s << (i ? ", " : "") << "(len " << r[i].length << ", x" << r[i].count << ", @" << r[i].pos << ")";
    s << "}";
    return s.str();
}

// ----------------------------------------------------------------- oracles
static vector<int> oracleSA(const string& T) {
    vector<pair<string, int>> v;
    for (size_t i = 0; i < T.size(); ++i) v.push_back({T.substr(i), static_cast<int>(i)});
    sort(v.begin(), v.end(), [](const pair<string, int>& a, const pair<string, int>& b) {
        // compare as unsigned bytes
        return lexicographical_compare(a.first.begin(), a.first.end(), b.first.begin(), b.first.end(),
                                       [](char x, char y) { return (unsigned char)x < (unsigned char)y; });
    });
    vector<int> sa;
    for (auto& p : v) sa.push_back(p.second);
    return sa;
}

static vector<int> oracleLCP(const string& T, const vector<int>& sa) {
    vector<int> lcp(sa.size(), 0);
    for (size_t i = 1; i < sa.size(); ++i) {
        int h = 0;
        while (sa[i] + h < (int)T.size() && sa[i - 1] + h < (int)T.size() && T[sa[i] + h] == T[sa[i - 1] + h]) ++h;
        lcp[i] = h;
    }
    return lcp;
}

// Straight from the definition: every distinct substring w with |w| >= L,
// >= 2 occurrences, >= 2 distinct "following symbols" (end-of-text = -1) and,
// for maximal repeats, >= 2 distinct "preceding symbols" (start-of-text = -1).
static vector<Repeat> oracleRepeats(const string& T, int L, pf::Mode mode = pf::Mode::Maximal) {
    const int n = T.size();
    if (L < 1) L = 1;
    set<string> seen;
    vector<Repeat> out;
    for (int len = L; len <= n; ++len) {
        for (int p = 0; p + len <= n; ++p) {
            string w = T.substr(p, len);
            if (!seen.insert(w).second) continue;
            int count = 0, first = -1;
            set<int> follow, precede;
            for (int q = 0; q + len <= n; ++q) {
                if (T.compare(q, len, w) == 0) {
                    if (first < 0) first = q;
                    ++count;
                    follow.insert(q + len < n ? (unsigned char)T[q + len] : -1);
                    precede.insert(q > 0 ? (unsigned char)T[q - 1] : -1);
                }
            }
            const bool leftOK = (mode == pf::Mode::RightMaximal) || precede.size() >= 2;
            if (count >= 2 && follow.size() >= 2 && leftOK) out.push_back({len, count, first});
        }
    }
    pf::canonicalSort(out);
    return out;
}

// All three approaches, in both output modes, checked against the oracle.
static void checkAll(const string& T, int L, const string& label) {
    pf::SuffixIndex naive(T, pf::SAMethod::Naive), dbl(T, pf::SAMethod::Doubling);
    for (pf::Mode mode : {pf::Mode::Maximal, pf::Mode::RightMaximal}) {
        const string tag = label + (mode == pf::Mode::Maximal ? " [maximal]" : " [right-maximal]");
        auto expect = oracleRepeats(T, L, mode);
        auto rb = pf::baselineRepeats(T, L, nullptr, mode);
        auto rn = naive.repeats(L, mode);
        auto rd = dbl.repeats(L, mode);
        CHECK(rb == expect, tag << " baseline " << show(rb) << " expected " << show(expect));
        CHECK(rn == expect, tag << " sa-naive " << show(rn) << " expected " << show(expect));
        CHECK(rd == expect, tag << " sa-doubling " << show(rd) << " expected " << show(expect));
    }
}

static void checkSA(const string& T, const string& label) {
    auto sa = oracleSA(T);
    auto lcp = oracleLCP(T, sa);
    pf::SuffixIndex a(T, pf::SAMethod::Naive), b(T, pf::SAMethod::Doubling);
    CHECK(a.sa() == sa, label << " naive SA");
    CHECK(b.sa() == sa, label << " doubling SA");
    CHECK(b.lcp() == lcp, label << " Kasai LCP");
}

// ----------------------------------------------------------------- sections
static void testHandWorked() {
    cout << "[1] hand-worked examples\n";
    // banana: SA = 5 3 1 0 4 2, LCP = 0 1 3 0 0 2 (worked in the design doc)
    {
        pf::SuffixIndex idx("banana");
        CHECK((idx.sa() == vector<int>{5, 3, 1, 0, 4, 2}), "banana SA");
        CHECK((idx.lcp() == vector<int>{0, 1, 3, 0, 0, 2}), "banana LCP");
        // right-maximal repeats (LCP-intervals): "ana" x2 @1, "na" x2 @2, "a" x3 @1
        const auto R = pf::Mode::RightMaximal;
        vector<Repeat> expR = {{3, 2, 1}, {2, 2, 2}, {1, 3, 1}};
        CHECK(idx.repeats(1, R) == expR, "banana right-maximal L=1 " << show(idx.repeats(1, R)));
        // maximal: "na" is dropped (both occurrences preceded by 'a' -> part of "ana")
        vector<Repeat> exp = {{3, 2, 1}, {1, 3, 1}};
        CHECK(idx.repeats(1) == exp, "banana maximal L=1 " << show(idx.repeats(1)));
        CHECK((idx.repeats(2) == vector<Repeat>{{3, 2, 1}}), "banana maximal L=2");
        CHECK((idx.repeats(3) == vector<Repeat>{{3, 2, 1}}), "banana maximal L=3");
        CHECK(idx.repeats(4).empty(), "banana L=4");
        checkAll("banana", 1, "banana");
    }
    // mississippi: SA = 10 7 4 1 0 9 8 6 3 5 2
    {
        pf::SuffixIndex idx("mississippi");
        CHECK((idx.sa() == vector<int>{10, 7, 4, 1, 0, 9, 8, 6, 3, 5, 2}), "mississippi SA");
        CHECK((idx.lcp() == vector<int>{0, 1, 1, 4, 0, 0, 1, 0, 2, 1, 3}), "mississippi LCP");
        // right-maximal: "issi" x2 @1, "ssi" x2 @2, "si" x2 @3, "i" x4 @1, "s" x4 @2, "p" x2 @8
        vector<Repeat> expR = {{4, 2, 1}, {3, 2, 2}, {2, 2, 3}, {1, 4, 1}, {1, 4, 2}, {1, 2, 8}};
        CHECK(idx.repeats(1, pf::Mode::RightMaximal) == expR, "mississippi right-maximal");
        // maximal: "ssi" (always after 'i') and "si" (always after 's') are dropped
        vector<Repeat> exp = {{4, 2, 1}, {1, 4, 1}, {1, 4, 2}, {1, 2, 8}};
        CHECK(idx.repeats(1) == exp, "mississippi maximal " << show(idx.repeats(1)));
        checkAll("mississippi", 1, "mississippi");
    }
    // abab: right-maximal "ab" x2 @0, "b" x2 @1; maximal only "ab"
    // ("a" is always followed by "b", "b" is always preceded by "a")
    {
        vector<Repeat> expR = {{2, 2, 0}, {1, 2, 1}};
        CHECK(pf::SuffixIndex("abab").repeats(1, pf::Mode::RightMaximal) == expR, "abab right-maximal");
        CHECK((pf::SuffixIndex("abab").repeats(1) == vector<Repeat>{{2, 2, 0}}), "abab maximal");
        checkAll("abab", 1, "abab");
    }
    // a phrase-level example
    {
        string T = "the cat sat. the cat ran.";
        auto r = pf::SuffixIndex(T).repeats(5);
        // maximal: only "the cat " (8 chars) at 0 and 13
        CHECK((r == vector<Repeat>{{8, 2, 0}}), "phrase example " << show(r));
        // right-maximal also lists its suffixes "he cat ", "e cat ", " cat "
        auto rr = pf::SuffixIndex(T).repeats(5, pf::Mode::RightMaximal);
        CHECK((rr == vector<Repeat>{{8, 2, 0}, {7, 2, 1}, {6, 2, 2}, {5, 2, 3}}), "phrase right-maximal " << show(rr));
        checkAll(T, 3, "phrase example");
    }
}

static void testEdgeCases() {
    cout << "[2] boundary / edge cases\n";
    CHECK(pf::SuffixIndex("").sa().empty(), "empty SA");
    CHECK(pf::SuffixIndex("").repeats(1).empty(), "empty repeats");
    CHECK(pf::baselineRepeats("", 1).empty(), "empty baseline");
    CHECK((pf::SuffixIndex("x").sa() == vector<int>{0}), "single char SA");
    CHECK(pf::SuffixIndex("x").repeats(1).empty(), "single char repeats");
    CHECK(pf::baselineRepeats("x", 1).empty(), "single char baseline");
    CHECK(pf::SuffixIndex("abcdef").repeats(1).empty(), "all distinct -> no repeats");
    CHECK(pf::SuffixIndex("aaaa").repeats(10).empty(), "L > n");
    // L = n-1: only possible repeat is when T = c^n
    CHECK((pf::SuffixIndex("aaaa").repeats(3) == vector<Repeat>{{3, 2, 0}}), "L = n-1 on aaaa");
    CHECK(pf::SuffixIndex("aaab").repeats(3).empty(), "L = n-1 on aaab");
    // L <= 0 is treated as 1 by the library (CLI rejects it)
    CHECK(pf::SuffixIndex("aa").repeats(0) == pf::SuffixIndex("aa").repeats(1), "L=0 treated as 1");
    checkAll("aa", 1, "aa");
    checkAll("ab", 1, "ab");
    // whitespace / newline text
    checkAll("a b\na b\n", 1, "whitespace");
}

static string fibonacciWord(int n) {
    string a = "a", b = "ab";
    while ((int)b.size() < n) { string c = b + a; a = b; b = c; }
    return b.substr(0, n);
}

static void testAdversarial() {
    cout << "[3] adversarial inputs\n";
    // all-equal: every prefix length 1..n-1 is a right-maximal repeat
    {
        string T(30, 'a');
        auto r = pf::SuffixIndex(T).repeats(1);
        CHECK(r.size() == 29, "a^30 gives 29 repeats, got " << r.size());
        CHECK((r.front() == Repeat{29, 2, 0}), "a^30 longest");
        CHECK((r.back() == Repeat{1, 30, 0}), "a^30 shortest count 30");
        checkAll(T, 1, "a^30");
        checkSA(T, "a^30");
    }
    checkAll("abcabcabcabc", 2, "periodic abc");
    checkAll(fibonacciWord(34), 1, "fibonacci");
    checkSA(fibonacciWord(100), "fibonacci-100");
    // embedded NUL bytes and bytes >= 128 (unsigned ordering)
    {
        string T = string("ab\0ab\0", 6) + "\xff\x80\xff\x80" + "ab";
        checkAll(T, 1, "NUL/high bytes");
        checkSA(T, "NUL/high bytes");
        auto sa = pf::SuffixIndex(T).sa();
        CHECK(T[sa.back()] == '\xff', "0xFF suffixes sort last (unsigned order)");
    }
    // a long planted phrase inside random noise
    {
        mt19937 rng(7);
        string noise, phrase = "to be or not to be, that is the question";
        for (int i = 0; i < 300; ++i) noise += char('a' + rng() % 26);
        string T = noise.substr(0, 100) + phrase + noise.substr(100, 100) + phrase + noise.substr(200);
        auto r = pf::SuffixIndex(T).repeats(20);
        CHECK(!r.empty() && r.front().length >= (int)phrase.size() && r.front().count == 2,
              "planted phrase found " << show(r));
        CHECK(pf::baselineRepeats(T, 20) == r, "planted phrase baseline agrees");
    }
}

static void testRandomised() {
    cout << "[4] randomised cross-validation vs oracle\n";
    mt19937 rng(12345);
    int cases = 0;
    for (int alpha : {1, 2, 3, 4, 26}) {
        for (int trial = 0; trial < 60; ++trial) {
            int n = rng() % 41;  // 0..40
            string T;
            for (int i = 0; i < n; ++i) T += char('a' + rng() % alpha);
            int L = 1 + rng() % 5;
            checkSA(T, "random SA '" + T + "'");
            checkAll(T, L, "random '" + T + "' L=" + to_string(L));
            ++cases;
        }
    }
    // larger strings: approaches vs each other (oracle too slow here)
    for (int alpha : {2, 4, 26}) {
        for (int trial = 0; trial < 5; ++trial) {
            string T;
            for (int i = 0; i < 2000; ++i) T += char('a' + rng() % alpha);
            int L = 1 + rng() % 8;
            auto rb = pf::baselineRepeats(T, L);
            pf::SuffixIndex a(T, pf::SAMethod::Naive), b(T, pf::SAMethod::Doubling);
            CHECK(a.sa() == b.sa(), "n=2000 SA naive == doubling");
            CHECK(b.repeats(L) == rb, "n=2000 alpha=" << alpha << " SA == baseline");
            ++cases;
        }
    }
    cout << "    " << cases << " random strings checked\n";
}

static void testQueries() {
    cout << "[5] queries and overlap counting\n";
    {
        string T = "aaaa";
        pf::SuffixIndex idx(T);
        CHECK(idx.count("aa") == 3, "aa in aaaa overlapping = 3");
        CHECK(pf::nonOverlappingCount(idx.positions("aa"), 2) == 2, "aa in aaaa non-overlapping = 2");
        CHECK(idx.count("aaaaa") == 0, "pattern longer than text");
        CHECK(idx.count("") == 4, "empty pattern matches every position");
        CHECK(pf::naiveCount(T, "aa") == 3, "naive overlapping = 3");
    }
    {
        pf::SuffixIndex idx("abracadabra");
        CHECK(idx.count("abra") == 2, "abra x2");
        CHECK((idx.positions("abra") == vector<int>{0, 7}), "abra positions");
        CHECK(idx.count("a") == 5, "a x5");
        CHECK(idx.count("z") == 0, "absent letter");
        CHECK(idx.count("ra") == 2, "pattern at end of text");
    }
    mt19937 rng(99);
    int checked = 0;
    for (int trial = 0; trial < 200; ++trial) {
        string T;
        int n = rng() % 200, alpha = 1 + rng() % 4;
        for (int i = 0; i < n; ++i) T += char('a' + rng() % alpha);
        pf::SuffixIndex idx(T);
        for (int q = 0; q < 10; ++q) {
            string P;
            int m = rng() % 6;
            for (int i = 0; i < m; ++i) P += char('a' + rng() % alpha);
            CHECK(idx.count(P) == pf::naiveCount(T, P), "random query '" << P << "' in '" << T << "'");
            ++checked;
        }
    }
    cout << "    " << checked << " random queries checked\n";
}

int main() {
    testHandWorked();
    testEdgeCases();
    testAdversarial();
    testRandomised();
    testQueries();
    cout << "\nRESULT: " << g_pass << " checks passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
