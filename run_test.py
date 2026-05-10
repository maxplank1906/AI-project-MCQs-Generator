#!/usr/bin/env python3
"""Test spacy and question_engine"""
import sys

print("Step 1: Loading spaCy...", file=sys.stderr)
sys.stderr.flush()

import spacy
try:
    nlp = spacy.load('en_core_web_md')
except:
    nlp = spacy.load('en_core_web_sm')

print("Step 2: spaCy loaded!", file=sys.stderr)
sys.stderr.flush()

print("Step 3: Importing question_engine...", file=sys.stderr)
sys.stderr.flush()

try:
    # Try to run the main block directly
    import re
    import random
    import string
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from collections import Counter
    
    # Now try importing from the file
    import importlib.util
    spec = importlib.util.spec_from_file_location("question_engine", "question_engine.py")
    qe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qe)
    
    print("Step 4: Module loaded successfully!", file=sys.stderr)
    sys.stderr.flush()
    
    sample = """
    The Taliban, which had continued to capture and contest territory across the country 
    despite ongoing peace talks with the Afghan government, ramped up attacks on ANDSF 
    bases and outposts and began to rapidly seize more cities. On August 6, 2021, the Taliban 
    captured the capital of southern Nimruz Province, the first provincial capital to fall. 
    Within days, the Taliban captured more than ten other capitals, including Mazar-i-Sharif 
    in the north and Jalalabad in the east, leaving Kabul the only major urban area under 
    government control. The Taliban entered Kabul on August 15, 2021. President Ashraf Ghani 
    fled the country, and the Taliban declared the Islamic Emirate of Afghanistan restored.
    The U.S.-led coalition formally ended its combat mission in 2014, after which the Afghan 
    National Defense and Security Forces faced significant challenges in holding territory.
    """
    
    print("Step 5: Running MCQ generation...", file=sys.stderr)
    sys.stderr.flush()
    
    mcqs = qe.generate_race_style_mcqs(sample, num_questions=5)
    
    print("=" * 60)
    print("RACE-STYLE MCQ GENERATION TEST")
    print("=" * 60)
    
    if not mcqs:
        print("No MCQs generated!")
    else:
        print(f"\nGenerated {len(mcqs)} MCQs:\n")
        for i, m in enumerate(mcqs, 1):
            print(f"Q{i}: {m['question']}")
            for j, opt in enumerate(m['options']):
                marker = "✓" if j == m['answer_idx'] else " "
                print(f"   [{marker}] {chr(65+j)}. {opt}")
            print()
    
except Exception as e:
    print(f"ERROR: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()
