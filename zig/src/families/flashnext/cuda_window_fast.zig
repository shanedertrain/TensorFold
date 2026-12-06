//! TF_FLASHNEXT_WINDOW_FAST: a drafted round's host steps taken together at two ranks (draws, rollbacks).
const environment = @import("sys").environment;

/// TF_FLASHNEXT_WINDOW_FAST (0 or 1): at --tp 2 a shared verify pass's draws are one grouped reduction (as on one card)
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    return environment.read(bool, "TF_FLASHNEXT_WINDOW_FAST", true) catch true;
}
