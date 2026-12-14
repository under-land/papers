// Alice observation hooks. These do not consume RNG values or modify search state.
#pragma once
#include <cstdint>
#include <vector>

namespace alice_trace {
using Callback = void (*)(long long, const int*, int, double, int,
                           unsigned long long, unsigned long long, unsigned long long, unsigned long long);
struct Sink {
    Callback callback = nullptr;
    bool evaluated = false;
    long long step = -1;
    unsigned long long full = 0, incremental = 0, cache_hits = 0, reporting = 0;
};
extern thread_local Sink sink;
inline void begin(Callback callback, bool evaluated) { sink = Sink{}; sink.callback = callback; sink.evaluated = evaluated; }
inline void end() { sink.callback = nullptr; }
inline void emit(const std::vector<int>& state, double energy, int kind) {
    if (sink.callback) sink.callback(sink.step, state.data(), state.size(), energy, kind,
                                     sink.full, sink.incremental, sink.cache_hits, sink.reporting);
}
inline void kept(const std::vector<int>& state, double energy) {
    if (sink.callback) { ++sink.step; emit(state, energy, 0); }
}
inline void full(const std::vector<int>& state, double energy) {
    if (sink.callback) { ++sink.full; if (sink.evaluated) emit(state, energy, 1); }
}
inline void incremental(const std::vector<int>& state, int bit, double energy) {
    if (sink.callback) {
        ++sink.incremental;
        if (sink.evaluated) { auto candidate = state; candidate[bit] ^= 1; emit(candidate, energy, 2); }
    }
}
inline void cached(const std::vector<int>& state, int bit, double energy) {
    if (sink.callback) {
        ++sink.cache_hits;
        if (sink.evaluated) { auto candidate=state; candidate[bit]^=1; emit(candidate,energy,3); }
    }
}
inline std::vector<int> binary(const std::int8_t* state, int size) {
    std::vector<int> result(size);
    for (int i=0; i<size; ++i) result[i] = (state[i]+1)/2;
    return result;
}
inline void kept_spins(const std::int8_t* state, int size, double energy) {
    if (sink.callback) kept(binary(state,size),energy);
}
inline void incremental_spins(const std::int8_t* state, int size, int bit, double energy) {
    if (sink.callback) {
        ++sink.incremental;
        if (sink.evaluated) { auto candidate = binary(state,size); candidate[bit] ^= 1; emit(candidate,energy,2); }
    }
}
inline void cached_spins(const std::int8_t* state, int size, int bit, double energy) {
    if (sink.callback) {
        ++sink.cache_hits;
        if (sink.evaluated) { auto candidate=binary(state,size); candidate[bit]^=1; emit(candidate,energy,3); }
    }
}
inline void full_spins(const std::int8_t* state, int size, double energy) {
    if (sink.callback) { ++sink.full; if(sink.evaluated) emit(binary(state,size),energy,1); }
}
}
