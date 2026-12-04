#include "models/qwen4exp/serve/qfn_slot_reset.hpp"

#include <cstdio>

namespace {

struct State {
    int* gdn;
    int ple_prev[2] = {23, 45};
    int ple_token = 67;
};

bool empty_window(const State& state) {
    return state.ple_prev[0] == -1 && state.ple_prev[1] == -1 && state.ple_token == -1;
}

bool check(bool ok, const char* message) {
    if (!ok) std::fprintf(stderr, "%s\n", message);
    return ok;
}

}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::reset_slot_state;
    int gdn = 0;
    State slot{&gdn}, solo_view = slot;
    bool pending = true;
    const auto drain = [&] {
        if (pending) *solo_view.gdn = 99;   // the last solo window writes through its alias
        pending = false;
        return true;
    };
    const auto clear = [&] {
        slot = {&gdn, {-1, -1}, -1};
        *slot.gdn = 0;
        return true;
    };
    if (!check(reset_slot_state(slot, &solo_view, drain, clear) && !pending && gdn == 0,
               "the old solo commit must land before the reused slot is cleared"))
        return 1;
    if (!check(empty_window(solo_view), "leaving the solo view must hand back an empty PLE window"))
        return 1;

    pending = true;
    if (!check(reset_slot_state(slot, static_cast<State*>(nullptr), drain, clear) && !pending && gdn == 0,
               "a slot without a bound view must also drain before clearing state"))
        return 1;

    gdn = 99;
    if (!check(!reset_slot_state(slot, &solo_view, [] { return false; }, clear) && gdn == 99,
               "a failed drain must leave the slot intact"))
        return 1;

    // Solo reuse after an already-drained request (e.g. post-kv_release before prefill_chunk(r.pos == 0)):
    // slot_read calls solo_leave(), which copies solo_view's PLE window back into slot.
    // reset_slot_state must clear solo_view's PLE window so solo_leave() cannot re-inject stale tokens.
    gdn = 0;
    pending = false;
    slot = {&gdn, {101, 102}, 103};
    solo_view = {&gdn, {201, 202}, 203};
    if (!check(reset_slot_state(slot, &solo_view, drain, clear) && empty_window(slot) && empty_window(solo_view),
               "already-drained solo reset must clear both slot and bound view PLE windows"))
        return 1;
    // Simulate solo_leave() copying bound view's PLE window back into slot before make_view/Prefill::Run.
    slot.ple_prev[0] = solo_view.ple_prev[0];
    slot.ple_prev[1] = solo_view.ple_prev[1];
    slot.ple_token = solo_view.ple_token;
    if (!check(empty_window(slot),
               "solo_leave after zero_slot must preserve an empty PLE window for the next prompt"))
        return 1;
    return 0;
}
