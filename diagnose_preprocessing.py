#!/usr/bin/env python3
"""
Diagnostic script to examine preprocessing.py structure and find the right place to add tokenization fix.
"""

import os
import sys

print("="*80)
print("PREPROCESSING.PY DIAGNOSTIC")
print("="*80)

# Check if file exists
filepath = "src/data/preprocessing.py"
if not os.path.exists(filepath):
    print(f"❌ File not found: {filepath}")
    print(f"   Current directory: {os.getcwd()}")
    print("\nPlease run this from the project root: ~/chatbot-nlu-cornell/")
    sys.exit(1)

print(f"✅ Found file: {filepath}\n")

# Read the file
with open(filepath, 'r') as f:
    lines = f.readlines()

print(f"File has {len(lines)} lines\n")
print("="*80)

# Find all class definitions
print("CLASSES FOUND:")
print("-"*80)
for i, line in enumerate(lines, 1):
    if line.strip().startswith('class '):
        class_name = line.strip().split()[1].rstrip(':')
        print(f"Line {i:4d}: {class_name}")

print("\n" + "="*80)

# Find all method definitions
print("METHODS FOUND:")
print("-"*80)
in_class = None
for i, line in enumerate(lines, 1):
    if line.strip().startswith('class '):
        in_class = line.strip().split()[1].rstrip(':')
    elif line.strip().startswith('def '):
        method_name = line.strip().split('(')[0].replace('def ', '')
        indent = len(line) - len(line.lstrip())
        if indent == 4:  # Class method
            print(f"Line {i:4d}: {in_class}.{method_name}()")

print("\n" + "="*80)

# Look for tokenize-related methods
print("TOKENIZATION-RELATED CODE:")
print("-"*80)
for i, line in enumerate(lines, 1):
    if 'tokenize' in line.lower() or 'word_tokenize' in line:
        print(f"Line {i:4d}: {line.rstrip()}")

print("\n" + "="*80)

# Check if contractions fix is already there
print("CHECKING FOR CONTRACTIONS FIX:")
print("-"*80)
has_contractions = any('"dont"' in line or "'dont'" in line for line in lines)
if has_contractions:
    print("✅ Found 'dont' in file - contractions dictionary may be present")
    for i, line in enumerate(lines, 1):
        if '"dont"' in line or "'dont'" in line:
            print(f"   Line {i:4d}: {line.rstrip()}")
else:
    print("❌ No 'dont' found - contractions fix NOT present")

print("\n" + "="*80)

# Show the actual tokenize method if it exists
print("SHOWING TOKENIZE METHOD (if exists):")
print("-"*80)
in_tokenize = False
method_lines = []
for i, line in enumerate(lines, 1):
    if 'def tokenize(self' in line or 'def tokenize(' in line:
        in_tokenize = True
        base_indent = len(line) - len(line.lstrip())
        method_lines.append((i, line))
    elif in_tokenize:
        current_indent = len(line) - len(line.lstrip())
        # Stop at next method or less indent
        if line.strip().startswith('def ') and current_indent <= base_indent:
            break
        method_lines.append((i, line))
        if len(method_lines) > 80:  # Safety limit
            break

if method_lines:
    print(f"Found tokenize method with {len(method_lines)} lines:\n")
    for line_num, line_content in method_lines:
        print(f"{line_num:4d}: {line_content}", end='')
else:
    print("❌ No tokenize method found with 'def tokenize(self' signature")

print("\n" + "="*80)

# Look for where word_tokenize is imported
print("IMPORTS:")
print("-"*80)
for i, line in enumerate(lines, 1):
    if 'import' in line and i < 30:  # Check first 30 lines
        print(f"Line {i:4d}: {line.rstrip()}")

print("\n" + "="*80)
print("DIAGNOSTIC COMPLETE")
print("="*80)
print("\nNext step: Copy this output and I'll give you the exact fix!")
