#!/usr/bin/env python3
"""
Universal fix script for tokenization in preprocessing.py

This script will:
1. Find where word_tokenize is called
2. Add contractions fix before it
3. Work regardless of class structure
"""

import os
import sys
import re

CONTRACTIONS_CODE = '''
        # CRITICAL FIX: Replace contractions before tokenization
        # This prevents fragmentation like "do n't" and creates coherent words like "dont"
        contractions = {
            "don't": "dont", "can't": "cant", "won't": "wont",
            "shouldn't": "shouldnt", "wouldn't": "wouldnt", "couldn't": "couldnt",
            "doesn't": "doesnt", "didn't": "didnt", "isn't": "isnt",
            "aren't": "arent", "wasn't": "wasnt", "weren't": "werent",
            "hasn't": "hasnt", "haven't": "havent", "hadn't": "hadnt",
            "i'm": "im", "you're": "youre", "he's": "hes", "she's": "shes",
            "it's": "its", "we're": "were", "they're": "theyre",
            "i've": "ive", "you've": "youve", "we've": "weve", "they've": "theyve",
            "i'll": "ill", "you'll": "youll", "he'll": "hell", "she'll": "shell",
            "we'll": "well", "they'll": "theyll",
            "i'd": "id", "you'd": "youd", "he'd": "hed", "she'd": "shed",
            "we'd": "wed", "they'd": "theyd",
            "what's": "whats", "where's": "wheres", "who's": "whos",
            "how's": "hows", "that's": "thats", "there's": "theres",
        }
        for old_form, new_form in contractions.items():
            text = text.replace(old_form, new_form)
'''

def fix_preprocessing_file():
    filepath = "src/data/preprocessing.py"
    
    if not os.path.exists(filepath):
        print(f"❌ Error: {filepath} not found")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Run this from: ~/chatbot-nlu-cornell/")
        return False
    
    print(f"📝 Reading {filepath}...")
    with open(filepath, 'r') as f:
        content = f.read()
        lines = content.split('\n')
    
    # Check if already fixed
    if '"dont": "dont"' in content or "'dont': 'dont'" in content:
        print("✅ Contractions fix already present!")
        return True
    
    print("🔧 Applying fix...")
    
    # Find where word_tokenize is called and add fix before it
    modified_lines = []
    fixed = False
    
    for i, line in enumerate(lines):
        # Look for word_tokenize call
        if 'word_tokenize' in line and not line.strip().startswith('#'):
            # Get the indentation of this line
            indent = len(line) - len(line.lstrip())
            indent_str = ' ' * indent
            
            # Check if we're in a method/function (has some indentation)
            if indent >= 4:
                # Check if contractions fix is NOT in previous 5 lines
                prev_5_lines = '\n'.join(lines[max(0, i-5):i])
                if 'contractions' not in prev_5_lines:
                    # Add the contractions fix before word_tokenize
                    print(f"   Found word_tokenize at line {i+1}")
                    print(f"   Adding contractions fix before it")
                    
                    # Add contractions code (properly indented)
                    contractions_lines = CONTRACTIONS_CODE.strip().split('\n')
                    for cont_line in contractions_lines:
                        # Adjust indentation to match the word_tokenize line
                        modified_lines.append(indent_str + cont_line.lstrip())
                    
                    modified_lines.append('')  # Add blank line
                    fixed = True
        
        # Add the original line
        modified_lines.append(line)
    
    if not fixed:
        print("❌ Could not find a good place to add the fix")
        print("   Showing where word_tokenize is used:")
        for i, line in enumerate(lines, 1):
            if 'word_tokenize' in line:
                print(f"      Line {i}: {line.strip()}")
        return False
    
    # Write back
    backup_path = filepath + '.backup'
    print(f"💾 Creating backup: {backup_path}")
    with open(backup_path, 'w') as f:
        f.write(content)
    
    print(f"✍️  Writing fixed file...")
    with open(filepath, 'w') as f:
        f.write('\n'.join(modified_lines))
    
    print("✅ Fix applied successfully!")
    return True


def verify_fix():
    """Verify the fix was applied correctly"""
    filepath = "src/data/preprocessing.py"
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    has_contractions = '"dont"' in content or "'dont'" in content
    has_replace_loop = 'for old_form, new_form in contractions.items()' in content
    
    print("\n" + "="*70)
    print("VERIFICATION")
    print("="*70)
    
    if has_contractions:
        print("✅ Contractions dictionary found")
    else:
        print("❌ Contractions dictionary NOT found")
    
    if has_replace_loop:
        print("✅ Replace loop found")
    else:
        print("❌ Replace loop NOT found")
    
    if has_contractions and has_replace_loop:
        print("\n🎉 Fix is complete and correct!")
        print("\nNext steps:")
        print("   1. rm -f data/processed/vocab.pkl")
        print("   2. rm -rf checkpoints/*")
        print("   3. python -m scripts.train_advanced")
        return True
    else:
        print("\n⚠️  Fix may be incomplete")
        return False


if __name__ == '__main__':
    print("="*70)
    print("PREPROCESSING.PY TOKENIZATION FIX")
    print("="*70)
    print()
    
    if fix_preprocessing_file():
        verify_fix()
    else:
        print("\n❌ Fix failed. Run diagnose_preprocessing.py to see file structure.")
    
    print("\n" + "="*70)
