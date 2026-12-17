"""Compatibility entry point for the shared decision space."""
from decision_space.tree import OUTPUT, Edge, build, choices, start

if __name__ == "__main__":
    import sys
    print(build(int(sys.argv[1]) if len(sys.argv)>1 else 6))
