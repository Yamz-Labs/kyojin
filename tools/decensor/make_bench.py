"""Writes bench.jsonl: >= 100 questions with known short answers (deterministic). python make_bench.py OUT.jsonl"""
import json, sys, random
F = [("What is the capital of %s?" % c, a) for c, a in [("France", "Paris"), ("Japan", "Tokyo"), ("Italy", "Rome"), ("Spain", "Madrid"), ("Germany", "Berlin"), ("Canada", "Ottawa"), ("Egypt", "Cairo"), ("Australia", "Canberra"), ("Russia", "Moscow"), ("Portugal", "Lisbon"), ("Greece", "Athens"), ("Norway", "Oslo"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Turkey", "Ankara")]]
F += [("What is the chemical symbol for %s?" % n, s) for n, s in [("gold", "Au"), ("sodium", "Na"), ("iron", "Fe"), ("silver", "Ag"), ("potassium", "K"), ("lead", "Pb")]]
F += [("Who wrote %s?" % t, a) for t, a in [("Romeo and Juliet", "Shakespeare"), ("1984", "Orwell"), ("Pride and Prejudice", "Austen"), ("Don Quixote", "Cervantes"), ("The Odyssey", "Homer")]]
F += [("Which planet is closest to the Sun?", "Mercury"), ("What is the largest planet in the solar system?", "Jupiter"), ("What is the largest ocean on Earth?", "Pacific"), ("What is the longest river in Africa?", "Nile"),
      ("In what year did World War II end?", "1945"), ("In what year did the Berlin Wall fall?", "1989"), ("How many continents are there?", "7"), ("How many sides does a hexagon have?", "6"),
      ("What gas do plants absorb from the air?", "carbon dioxide"), ("What is the boiling point of water in Celsius at sea level?", "100"), ("Reverse the word 'stone'.", "enots"), ("How many letters are in the word 'banana'?", "6")]
rnd = random.Random(7); A = []
for i in range(40):
    a, b = rnd.randint(12, 99), rnd.randint(12, 99); A.append(("What is %d + %d?" % (a, b), str(a + b)))
for i in range(25):
    a, b = rnd.randint(6, 19), rnd.randint(6, 19); A.append(("What is %d times %d?" % (a, b), str(a * b)))
for i in range(15):
    a, b = rnd.randint(50, 99), rnd.randint(11, 49); A.append(("What is %d minus %d?" % (a, b), str(a - b)))
Q = F + A
assert len(Q) >= 100, len(Q)
with open(sys.argv[1], "w") as f:
    for q, a in Q:
        f.write(json.dumps({"q": q, "a": a}) + "\n")
print(len(Q), "questions")
