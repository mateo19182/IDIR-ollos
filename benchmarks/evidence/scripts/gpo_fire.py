"""GPO's own test script on its 28 FIRE sample pairs, with a small stand-in for the one pytorch3d function it needs.

gpo_fire.py [GPO options]
"""
import os, runpy, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.environ["WORK"] + "/dl/gpo/repo")
sys.path[:0] = [HERE + "/shim", os.getcwd()]
sys.argv = ["gpo.py", "--print_freq", "0"] + sys.argv[1:]
runpy.run_path("gpo.py", run_name="__main__")
