import sys
import os

print("Current directory:")
print(os.getcwd())

print("\nPython path:")
for p in sys.path:
    print(p)

print("\nTrying import...")

import src

print("SUCCESS")