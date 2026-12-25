// sim TOP LIST LEAD MODE TEST_START : replay of the expert cache with uploads that run in the background at a fixed number of experts per layer step.
// TOP u8 [T][40][8] real experts, LIST u8 [T][40][32] guesses for that layer (best first), known LEAD layers earlier (LEAD 40 = when the word starts).
// MODE react = only upload what was missed; guess = upload guesses first, then misses; oracle = upload the real experts of the coming layer first.
// One word at a time, LRU eviction, misses are computed by the CPU (nobody waits). hit = share of used experts already on the GPU; full = layers whose 8 experts are all there.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iterator>
#include <list>
#include <vector>
typedef std::vector<uint8_t> V; static V rd(const char * p) { std::ifstream f(p, std::ios::binary); return V((std::istreambuf_iterator<char>(f)), {}); }
int main(int c, char ** v) {
    V top = rd(v[1]), li = rd(v[2]); const int lead = atoi(v[3]), T = top.size() / 320, T0 = atoi(v[5]); const bool G = !strcmp(v[4], "guess"), O = !strcmp(v[4], "oracle");
    for (int C : {544, 1269, 1903}) for (double B : {0.5, 1., 2., 4.}) { double best[5] = {-1};
        for (int M : {8, 12, 16, 24}) { if (!G && M != 8) continue;
            std::list<int> L; std::vector<std::list<int>::iterator> it(10240); std::vector<char> in(10240, 0), used(10240, 0); struct J { int e; long due; }; std::deque<J> q, m; double cr = 0; long hit = 0, full = 0, n = 0, up = 0, waste = 0;
            auto put = [&](int e, bool cnt) { if ((int) L.size() >= C) { int x = L.back(); L.pop_back(); in[x] = 0; if (cnt && !used[x]) waste++; } L.push_front(e); it[e] = L.begin(); in[e] = 1; used[e] = 0; up += cnt; };
            auto touch = [&](int e) { L.splice(L.begin(), L, it[e]); };
            for (long s = 0; s < long(T) * 40; ++s) { const int t = s / 40, l = s % 40; const bool cnt = t >= T0; int h = 0;
                for (int k = 0; k < 8; ++k) { const int e = l * 256 + top[s * 8 + k]; if (in[e]) { h++; used[e] = 1; touch(e); } else m.push_back({e, s + 40}); }
                if (cnt) { hit += h; full += h == 8; n++; }
                // guesses that become known now: for layer s+lead, or for the whole next word when lead is 40
                auto plan = [&](long d) { if (d >= long(T) * 40) return; const uint8_t * p = O ? &top[d * 8] : &li[d * 32]; for (int k = 0; k < (O ? 8 : M); ++k) { const int e = (d % 40) * 256 + p[k]; if (in[e]) touch(e); else q.push_back({e, d}); } };
                if (G || O) { if (lead < 40) plan(s + lead); else if (l == 39) for (int k = 1; k <= 40; ++k) plan(s + k); }
                cr = std::min(cr + B, B + 1);
                while (cr >= 1) { J j; if (!q.empty()) { j = q.front(); q.pop_front(); if (j.due <= s || in[j.e]) continue; } else if (!m.empty()) { j = m.front(); m.pop_front(); if (j.due <= s || in[j.e]) continue; } else break; put(j.e, cnt); cr -= 1; } }
            if (100. * hit / n / 8 > best[0]) { best[0] = 100. * hit / n / 8; best[1] = 100. * full / n; best[2] = double(up) / (n / 40); best[3] = up ? 100. * waste / up : 0; best[4] = M; } }
        printf("cache %d uploads/layer %.1f hit %.1f full %.1f uploads/word %.0f unused %.0f%% guesses %.0f\n", C, B, best[0], best[1], best[2], best[3], best[4]); }
}
