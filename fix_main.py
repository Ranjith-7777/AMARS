os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(DIRTY_DIR, exist_ok=True)

# Auto-reset feedback log for clean paper run
import shutil
_fb = os.path.join(RESULTS_DIR, "feedback_log.json")
if os.path.exists(_fb):
    shutil.copy(_fb, _fb.replace(".json", "_backup.json"))
    os.remove(_fb)
    print("Feedback log reset (backup saved)")
