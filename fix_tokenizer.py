# Fix the padding token in knowledge_distillation.py

import re

with open('src/training/knowledge_distillation.py', 'r') as f:
    content = f.read()

# Find the __init__ method and add padding token fix after loading tokenizer
old_code = """        self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
        self.teacher_model = AutoModelForCausalLM.from_pretrained(teacher_model_name)"""

new_code = """        self.teacher_tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
        # Fix: Set padding token to eos_token
        self.teacher_tokenizer.pad_token = self.teacher_tokenizer.eos_token
        self.teacher_model = AutoModelForCausalLM.from_pretrained(teacher_model_name)"""

content = content.replace(old_code, new_code)

with open('src/training/knowledge_distillation.py', 'w') as f:
    f.write(content)

print("✅ Fixed tokenizer padding!")
