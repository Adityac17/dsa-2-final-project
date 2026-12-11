// ============================================================================
//  phrasefinder - command-line driver
//
//  find   <file> [--min L] [--algo sa|sa-naive|baseline] [--top K] [--right]
//         Print repeated phrases (maximal repeats, length >= L);
//         --right lists right-maximal repeats (raw LCP-intervals) instead.
//  count  <file> <pattern>
//         Overlapping and non-overlapping occurrence counts of a pattern.
//  sa     <file>
//         Print the suffix array and LCP table (for hand-checking small inputs).
//  bench  <file> --algo sa|sa-naive|baseline [--min L]
//         One timed run; prints a single CSV row (used by bench/run_bench.py).
//  qbench <file> [--queries Q] [--m M] [--seed S]
//         Query benchmark: SA binary search vs naive scan; prints a CSV row.
// ============================================================================
#include "phrase_finder.hpp"

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

using namespace std;
using Clock = chrono::steady_clock;

static string readFile(const string& path) {
    ifstream in(path, ios::binary);
    if (!in) throw runtime_error("cannot open file: " + path);
    ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Peak resident set size of this process in bytes.
static long long peakRSS() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
    return static_cast<long long>(ru.ru_maxrss);          // bytes on macOS
#else
    return static_cast<long long>(ru.ru_maxrss) * 1024;   // KiB on Linux
#endif
}

static double msSince(Clock::time_point t0) {
    return chrono::duration<double, milli>(Clock::now() - t0).count();
}

// Order-independent fingerprint of a result list (results are canonical-sorted).
static unsigned long long fingerprint(const vector<pf::Repeat>& r) {
    unsigned long long h = 1469598103934665603ULL;
    auto mix = [&](long long x) { h ^= static_cast<unsigned long long>(x); h *= 1099511628211ULL; };
    for (const auto& x : r) { mix(x.length); mix(x.count); mix(x.pos); }
    return h;
}

static string printable(const string& T, int pos, int len, int maxShow = 60) {
    string s;
    const int shown = min(len, maxShow);
    for (int i = 0; i < shown; ++i) {
        unsigned char c = static_cast<unsigned char>(T[pos + i]);
        if (c == '\n') s += "\\n";
        else if (c == '\t') s += "\\t";
        else if (c < 32 || c == 127) { char buf[8]; snprintf(buf, sizeof buf, "\\x%02x", c); s += buf; }
        else s += static_cast<char>(c);
    }
    if (len > maxShow) s += "...";
    return s;
}

struct Args {
    vector<string> pos;
    int minLen = 8, top = 20, queries = 1000, m = 10;
    unsigned seed = 42;
    string algo = "sa";
    pf::Mode mode = pf::Mode::Maximal;
};

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 2; i < argc; ++i) {
        string s = argv[i];
        auto next = [&]() -> string {
            if (i + 1 >= argc) throw runtime_error("missing value after " + s);
            return argv[++i];
        };
        if (s == "--min") a.minLen = stoi(next());
        else if (s == "--top") a.top = stoi(next());
        else if (s == "--algo") a.algo = next();
        else if (s == "--queries") a.queries = stoi(next());
        else if (s == "--m") a.m = stoi(next());
        else if (s == "--right") a.mode = pf::Mode::RightMaximal;
        else if (s == "--seed") a.seed = static_cast<unsigned>(stoul(next()));
        else a.pos.push_back(s);
    }
    if (a.minLen < 1) throw runtime_error("--min must be >= 1");
    if (a.algo != "sa" && a.algo != "sa-naive" && a.algo != "baseline")
        throw runtime_error("--algo must be sa, sa-naive or baseline");
    return a;
}

static vector<pf::Repeat> runAlgo(const string& algo, const string& T, int L, pf::Mode mode,
                                  double& buildMs, double& extractMs, pf::BuildStats& st,
                                  size_t& indexBytes) {
    indexBytes = 0;
    if (algo == "baseline") {
        auto t0 = Clock::now();
        auto r = pf::baselineRepeats(T, L, &st, mode);
        buildMs = 0;
        extractMs = msSince(t0);
        return r;
    }
    auto t0 = Clock::now();
    pf::SuffixIndex idx(T, algo == "sa-naive" ? pf::SAMethod::Naive : pf::SAMethod::Doubling);
    buildMs = msSince(t0);
    auto t1 = Clock::now();
    auto r = idx.repeats(L, mode);
    extractMs = msSince(t1);
    st = idx.stats();
    indexBytes = idx.indexBytes();
    return r;
}

static int cmdFind(const Args& a) {
    if (a.pos.empty()) throw runtime_error("usage: find <file> [--min L] [--algo ..] [--top K]");
    const string T = readFile(a.pos[0]);
    double b, e; pf::BuildStats st; size_t ib;
    auto r = runAlgo(a.algo, T, a.minLen, a.mode, b, e, st, ib);
    cout << "text length n = " << T.size() << ", min length L = " << a.minLen
         << ", algorithm = " << a.algo << "\n";
    cout << "repeated phrases (" << (a.mode == pf::Mode::Maximal ? "maximal" : "right-maximal")
         << ", length >= L): " << r.size() << "\n";
    cout << "build " << b << " ms, extract " << e << " ms\n\n";

    // Rank for display: most frequent first, then longer, then leftmost.
    vector<pf::Repeat> shown = r;
    sort(shown.begin(), shown.end(), [](const pf::Repeat& x, const pf::Repeat& y) {
        if (x.count != y.count) return x.count > y.count;
        if (x.length != y.length) return x.length > y.length;
        return x.pos < y.pos;
    });
    if (static_cast<int>(shown.size()) > a.top) shown.resize(a.top);

    pf::SuffixIndex idx(T);  // for non-overlapping counts of the displayed phrases
    printf("%-6s %-8s %-8s %-8s  %s\n", "len", "count", "non-ovl", "first@", "phrase");
    for (const auto& x : shown) {
        auto pos = idx.positions(string_view(T).substr(x.pos, x.length));
        printf("%-6d %-8d %-8d %-8d  \"%s\"\n", x.length, x.count,
               pf::nonOverlappingCount(pos, x.length), x.pos, printable(T, x.pos, x.length).c_str());
    }
    if (!r.empty()) {
        auto longest = r.front();  // canonical order: longest first
        cout << "\nlongest repeated phrase: length " << longest.length << " x" << longest.count
             << " \"" << printable(T, longest.pos, longest.length) << "\"\n";
    }
    return 0;
}

static int cmdCount(const Args& a) {
    if (a.pos.size() < 2) throw runtime_error("usage: count <file> <pattern>");
    const string T = readFile(a.pos[0]);
    const string& P = a.pos[1];
    pf::SuffixIndex idx(T);
    auto pos = idx.positions(P);
    cout << "pattern \"" << P << "\": overlapping = " << pos.size()
         << ", non-overlapping = " << pf::nonOverlappingCount(pos, static_cast<int>(P.size()))
         << ", naive scan = " << pf::naiveCount(T, P) << "\n";
    return 0;
}

static int cmdSA(const Args& a) {
    if (a.pos.empty()) throw runtime_error("usage: sa <file>");
    const string T = readFile(a.pos[0]);
    pf::SuffixIndex idx(T);
    printf("%-4s %-4s %-4s  %s\n", "i", "SA", "LCP", "suffix");
    for (size_t i = 0; i < T.size(); ++i)
        printf("%-4zu %-4d %-4d  %s\n", i, idx.sa()[i], idx.lcp()[i],
               printable(T, idx.sa()[i], static_cast<int>(T.size()) - idx.sa()[i]).c_str());
    return 0;
}

// CSV: algo,n,L,build_ms,extract_ms,total_ms,repeats,peak_rss_delta,index_bytes,
//      rounds,comparisons,levels,hashed_chars,peak_map_entries,fingerprint
static int cmdBench(const Args& a) {
    if (a.pos.empty()) throw runtime_error("usage: bench <file> --algo X [--min L]");
    const string T = readFile(a.pos[0]);
    const long long rss0 = peakRSS();
    double b, e; pf::BuildStats st; size_t ib;
    auto r = runAlgo(a.algo, T, a.minLen, a.mode, b, e, st, ib);
    const long long rss1 = peakRSS();
    printf("%s,%zu,%d,%.4f,%.4f,%.4f,%zu,%lld,%zu,%lld,%lld,%lld,%lld,%lld,%llu\n",
           a.algo.c_str(), T.size(), a.minLen, b, e, b + e, r.size(), rss1 - rss0, ib,
           st.rounds, st.comparisons, st.levels, st.hashedChars, st.peakMapEntries, fingerprint(r));
    return 0;
}

// CSV: n,queries,m,build_ms,sa_query_us,naive_query_us,hits,agree
static int cmdQBench(const Args& a) {
    if (a.pos.empty()) throw runtime_error("usage: qbench <file> [--queries Q] [--m M]");
    const string T = readFile(a.pos[0]);
    const int n = static_cast<int>(T.size());
    if (n < a.m) throw runtime_error("text shorter than pattern length");

    // Half of the patterns are taken from the text (guaranteed hits),
    // half are random lowercase strings (mostly misses).
    mt19937 rng(a.seed);
    vector<string> pats;
    for (int q = 0; q < a.queries; ++q) {
        if (q % 2 == 0) {
            int p = uniform_int_distribution<int>(0, n - a.m)(rng);
            pats.push_back(T.substr(p, a.m));
        } else {
            string s(a.m, 'a');
            for (char& c : s) c = static_cast<char>('a' + uniform_int_distribution<int>(0, 25)(rng));
            pats.push_back(s);
        }
    }
    auto t0 = Clock::now();
    pf::SuffixIndex idx(T);
    const double buildMs = msSince(t0);

    long long hitsSA = 0, hitsNaive = 0;
    auto t1 = Clock::now();
    for (const auto& P : pats) hitsSA += idx.count(P);
    const double saUs = chrono::duration<double, micro>(Clock::now() - t1).count() / pats.size();

    auto t2 = Clock::now();
    for (const auto& P : pats) hitsNaive += pf::naiveCount(T, P);
    const double naiveUs = chrono::duration<double, micro>(Clock::now() - t2).count() / pats.size();

    printf("%d,%d,%d,%.4f,%.4f,%.4f,%lld,%d\n", n, a.queries, a.m, buildMs, saUs, naiveUs,
           hitsSA, hitsSA == hitsNaive ? 1 : 0);
    return hitsSA == hitsNaive ? 0 : 2;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "usage: phrasefinder find|count|sa|bench|qbench <file> [options]\n";
        return 1;
    }
    try {
        const string cmd = argv[1];
        const Args a = parse(argc, argv);
        if (cmd == "find") return cmdFind(a);
        if (cmd == "count") return cmdCount(a);
        if (cmd == "sa") return cmdSA(a);
        if (cmd == "bench") return cmdBench(a);
        if (cmd == "qbench") return cmdQBench(a);
        cerr << "unknown command: " << cmd << "\n";
        return 1;
    } catch (const exception& ex) {
        cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
