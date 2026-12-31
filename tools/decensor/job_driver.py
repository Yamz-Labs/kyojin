"""Runner-job wrapper: waits for the pack copy flag, then runs recipe.py with the given args. python job_driver.py FLAGFILE -- recipe args..."""
import os, runpy, sys, time
i = sys.argv.index("--"); flag = sys.argv[1]
while not (os.path.exists(flag) and "rc=0" in open(flag).read()):
    time.sleep(20)
sys.argv = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipe.py")] + sys.argv[i + 1:]
runpy.run_path(sys.argv[0], run_name="__main__")
