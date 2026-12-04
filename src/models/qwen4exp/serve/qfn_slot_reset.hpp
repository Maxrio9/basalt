#pragma once

namespace basalt::models::qwen4exp::serve {

// The verifier's bound view shares device state with the slot but keeps its own PLE token window.
template <class State, class Drain, class Clear>
bool reset_slot_state(State& slot, State* bound, Drain drain, Clear clear) {
    if (!drain() || !clear()) return false;
    if (bound != nullptr) {
        bound->ple_prev[0] = slot.ple_prev[0];
        bound->ple_prev[1] = slot.ple_prev[1];
        bound->ple_token = slot.ple_token;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
