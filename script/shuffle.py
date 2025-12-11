import sys
import random

if len(sys.argv) != 2:
    print("Usage: python shuffle.py <file>")
    sys.exit(1)

with open(sys.argv[1], 'r') as f:
    lines = f.readlines()

random.shuffle(lines)

with open(sys.argv[1], 'w') as f:
    f.writelines(lines)
