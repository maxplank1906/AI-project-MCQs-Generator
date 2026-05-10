#!/usr/bin/env python3
"""Quick test of question_engine.py"""

from question_engine import generate_race_style_mcqs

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

print("=" * 60)
print("RACE-STYLE MCQ GENERATION TEST")
print("=" * 60)

mcqs = generate_race_style_mcqs(sample, num_questions=5)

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

print("Done.")
