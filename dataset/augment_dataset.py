import json
import csv
import random
import os
import copy

# Target count per class
TARGET_COUNT = 2000

# Input and output paths
DATA_DIR = r"c:\Users\USER\Downloads\at\alpha\dataset"
INPUT_JSONL = os.path.join(DATA_DIR, "atina_icl1_dataset.jsonl")
OUTPUT_JSONL = os.path.join(DATA_DIR, "atina_icl1_dataset_balanced.jsonl")
OUTPUT_CSV = os.path.join(DATA_DIR, "atina_icl1_dataset_balanced.csv")

# Vocabularies for templates
vocab = {
    "policy": ["return", "refund", "cancellation", "shipping", "privacy", "data retention", "late delivery compensation", "AML/KYC", "fraud", "warranty"],
    "k_action": ["reset my password", "change my email", "invite a team member", "get an API key", "close my account", "file a claim", "package my item", "track my delivery", "apply a discount code", "set up webhooks", "block my card"],
    "process": ["refund process", "cancellation process", "NIN verification", "BVN verification", "claims process", "setup process", "onboarding process"],
    "resource": ["API calls", "storage", "users", "projects", "transfers", "monthly bandwidth", "file upload size"],
    "integration": ["Google Workspace", "Notion", "Slack", "Paystack", "Flutterwave", "third-party logistics", "webhook integrations", "Zapier"],
    "info": ["pricing tiers", "delivery time", "SLA for enterprise", "cut-off time for same-day delivery", "interest rate", "transfer limit", "withdrawal fee", "shipping cost"],
    
    "product": ["laptops", "smartphones", "shoes", "solar inverters", "mechanical keyboards", "generators", "routers", "baby formula", "printers", "yoga mats", "standing desks", "skincare products", "running shoes", "dumbbells", "earbuds"],
    "price": ["50k", "100000 naira", "150k", "20k", "200000 naira", "100k", "10000", "5000", "30k"],
    "use_case": ["a small business", "remote work", "a growing startup", "home use", "an office", "gaming", "a 5 year old", "graphics design work", "a wedding"],
    "plan": ["savings", "subscription", "shipping", "business", "enterprise", "standard", "express", "student"],
    
    "order": ["order", "purchase", "item", "package", "parcel", "delivery", "subscription", "account", "transaction"],
    "balance": ["balance", "savings wallet", "account balance", "loan balance", "available credit limit", "outstanding balance"],
    "transaction": ["payment", "transfer", "deposit", "withdrawal", "card charge", "subscription renewal"],
    "shipment": ["shipment", "package", "waybill", "delivery", "parcel", "freight"],
    "id_str": ["NG1234", "AB-992", "ORD-112", "7841", "EC-22910", "LG-4490", "WB-9920", "TK-5512"],
    
    "authority": ["the police", "FCCPC", "social media", "my lawyer", "Twitter", "the consumer protection agency", "your CEO"],
    "time": ["a month", "2 weeks", "5 days", "3 weeks", "over 48 hours", "a very long time", "ages"],
    "issue": ["ticket", "problem", "complaint", "order", "refund", "missing package", "account block"],
    
    "clarify_thing": ["the thing", "it", "my request", "the previous issue", "the other one", "that situation", "the process", "this", "the order I mentioned", "what I sent earlier"],
    "clarify_action": ["do the thing", "cancel", "reverse this", "fix it", "change it", "stop it", "reset it", "switch it", "move it", "block it", "try again"],
    "context_marker": [
        "but I'm not sure what exactly",
        "but I didn't finish my thought",
        "I think",
        "or something like that",
        "I'm not sure how to explain it",
        "if that makes sense"
    ],
    
    "greeting": ["Hello", "Hi", "Good morning", "Good afternoon", "Good evening", "Hey", "Sup", "Yo", "Howdy", "Sannu", "Ndewo"],
    "farewell": ["Goodbye", "Bye", "See you later", "Thanks", "Cheers", "Have a great day", "Speak later", "I'll check back tomorrow"],
    "praise": ["You are very helpful", "Nice, very smooth", "Great UI", "You seem smart", "I like this chat feature", "This is cool", "Fantastic help"],
    "smalltalk": ["How are you?", "Are you human?", "Do you have feelings?", "What is your name?", "Can you tell me a joke?", "Are you ChatGPT?", "What's the weather like?", "Do you ever get tired?"]
}

templates = {
    "KNOWLEDGE": [
        "What is your {policy} policy?",
        "How do I {k_action}?",
        "Can you explain the {process}?",
        "Is there a limit on {resource}?",
        "Do you support {integration}?",
        "I need to know about {info}.",
        "Please provide details on your {policy} policy.",
        "Where can I find information about {process}?",
        "What is the maximum limit for {resource}?",
        "Tell me more about {integration} integration."
    ],
    "COMMERCE": [
        "Show me {product}.",
        "What {product} do you have under {price}?",
        "Recommend a {product} for {use_case}.",
        "Do you sell {product}?",
        "I want to buy {product}.",
        "Compare your {plan} plans.",
        "Which {plan} plan is best for {use_case}?",
        "Are there any deals on {product} today?",
        "I need a {product} that costs less than {price}.",
        "What are your options for {product}?"
    ],
    "ACTION": [
        "Where is my {order}?",
        "Check the status of my {order}.",
        "What is my current {balance}?",
        "Did my {transaction} go through?",
        "Track my {shipment} with tracking number {id_str}.",
        "Cancel my {order} with ID {id_str} immediately.",
        "Show me my last {transaction}.",
        "Can you verify if my {transaction} was successful?",
        "I want to see my {balance} now.",
        "Please check {order} {id_str} for me."
    ],
    "ESCALATION": [
        "I want to speak to a human.",
        "This is unacceptable, connect me to a manager.",
        "I am reporting this to {authority}.",
        "My {issue} has been unresolved for {time}.",
        "Your service is terrible, get me a real agent.",
        "I demand to speak to a supervisor.",
        "If you don't fix this, I will go to {authority}.",
        "It has been {time} and nobody has helped me with my {issue}.",
        "I am very disappointed with this service.",
        "This is a formal complaint about my {issue}.",
        "I would appreciate speaking with a human agent about my {issue}.",
        "Could you please escalate my {issue} to a senior team member?",
        "I prefer to handle my {issue} with a live representative.",
        "Is there a way to get a callback regarding my {issue}?",
        "Kindly transfer me to someone who can resolve my {issue}."
    ],
    "CLARIFICATION": [
        "I want to {clarify_action}, {context_marker}.",
        "Help me with {clarify_thing}, {context_marker}.",
        "What about {clarify_thing}?",
        "{clarify_thing} failed, {context_marker}.",
        "I need to {clarify_action} now, {context_marker}.",
        "Can you fix {clarify_thing}?",
        "I meant {clarify_thing}.",
        "Please {clarify_action}, {context_marker}.",
        "Just handle {clarify_thing} for me.",
        "What happened to {clarify_thing}?"
    ],
    "GENERAL_CHAT": [
        "{greeting}.",
        "{greeting}, I need some help.",
        "{farewell}.",
        "Okay, {farewell}.",
        "{praise}.",
        "Wow, {praise}.",
        "{smalltalk}",
        "Just testing this out.",
        "I am just browsing.",
        "I'll reach out again later."
    ]
}

verticals = ["ecommerce", "saas", "fintech", "logistics"]

def generate_sentence(label):
    prefixes = ["", "", "", "Please tell me, ", "Hi, ", "Hello, ", "Quick question: ", "I need to know, ", "Can you help me? ", "Excuse me, "]
    suffixes = ["", "", "", " please.", " right now.", " ASAP.", " thanks.", " thank you.", " over here.", " today."]
    
    template = random.choice(templates[label])
    max_iters = 20
    iters = 0
    while "{" in template and iters < max_iters:
        start = template.find("{")
        end = template.find("}")
        if end == -1:
            break
        key = template[start+1:end]
        if key not in vocab:
            break  # skip unknown key
        replacement = random.choice(vocab[key])
        template = template[:start] + replacement + template[end+1:]
        iters += 1
        
    prefix = random.choice(prefixes)
    suffix = random.choice(suffixes)
    
    # Capitalize the first letter of template if there is no prefix, otherwise lowercase the template
    if prefix:
        if len(template) > 0:
            template = template[0].lower() + template[1:]
    
    # Add punctuation logic
    if suffix and template and template[-1] in ['.', '?', '!']:
        template = template[:-1]
        
    res = prefix + template + suffix
    
    # Randomly make lowercase or uppercase first letter for variety
    if random.random() < 0.2:
        res = res.lower()
    
    # Remove punctuation randomly
    if random.random() < 0.3 and res and res[-1] in ['.', '?', '!']:
        res = res[:-1]
        
    # Prevent spaces at the end
    return res.strip()

def main():
    # 1. Load and deduplicate
    existing_data = []
    seen_texts = set()
    
    if os.path.exists(INPUT_JSONL):
        with open(INPUT_JSONL, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                entry = json.loads(line)
                txt = entry.get('text', '').strip().lower()
                if txt not in seen_texts:
                    seen_texts.add(txt)
                    existing_data.append(entry)
    
    print(f"Loaded {len(existing_data)} unique examples from original dataset.")
    
    # 2. Count existing label distribution
    label_counts = {
        "KNOWLEDGE": 0, "COMMERCE": 0, "ACTION": 0, 
        "GENERAL_CHAT": 0, "CLARIFICATION": 0, "ESCALATION": 0
    }
    
    for entry in existing_data:
        for lbl in entry.get('labels', []):
            if lbl in label_counts:
                label_counts[lbl] += 1
                
    print("Current label counts:", label_counts)
    
    # 3. Generate synthetic data to balance
    generated_data = []
    next_id = max([e.get('id', 0) for e in existing_data]) + 1 if existing_data else 1
    
    for label in label_counts.keys():
        needed = TARGET_COUNT - label_counts[label]
        
        while needed > 0:
            new_text = generate_sentence(label)
            if new_text.lower() not in seen_texts:
                seen_texts.add(new_text.lower())
                
                # Create entry
                vert = random.choice(verticals)
                entry = {
                    "id": next_id,
                    "text": new_text,
                    "labels": [label],
                    "vertical": vert,
                    "is_multilabel": False
                }
                generated_data.append(entry)
                next_id += 1
                needed -= 1
                
    print(f"Generated {len(generated_data)} new examples.")
    
    # Combine and shuffle
    final_data = existing_data + generated_data
    random.shuffle(final_data)
    
    # Reassign IDs after shuffle for neatness
    for i, entry in enumerate(final_data):
        entry['id'] = i + 1
        
    # 4. Save to JSONL
    with open(OUTPUT_JSONL, 'w', encoding='utf-8') as f:
        for entry in final_data:
            f.write(json.dumps(entry) + "\n")
            
    print(f"Saved JSONL to {OUTPUT_JSONL}")
    
    # 5. Save to CSV
    with open(OUTPUT_CSV, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "labels", "vertical", "is_multilabel"])
        for entry in final_data:
            writer.writerow([
                entry['id'],
                entry['text'],
                ",".join(entry['labels']),
                entry['vertical'],
                entry['is_multilabel']
            ])
            
    print(f"Saved CSV to {OUTPUT_CSV}")
    
    # Final counts check
    final_counts = {k: 0 for k in label_counts.keys()}
    for entry in final_data:
        for lbl in entry.get('labels', []):
            if lbl in final_counts:
                final_counts[lbl] += 1
    print("Final balanced label counts:", final_counts)
    print(f"Total dataset size: {len(final_data)}")

    # Sanity check for template bleed
    from collections import Counter
    all_texts = [e['text'].lower() for e in final_data]
    dupes = [t for t, c in Counter(all_texts).items() if c > 1]
    print(f"Duplicate texts remaining: {len(dupes)}")

if __name__ == "__main__":
    main()
