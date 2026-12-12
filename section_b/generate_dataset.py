"""Generate source-grounded synthetic complaints and a blinded review sample."""

import argparse
import json
import random
from pathlib import Path

from validate_dataset import FIELDS, WORD, audit, write_jsonl


SCENARIOS = {
    "late_delivery": (
        ("The courier missed the promised delivery window and the tracking screen never updated.", "Courier ne promised time miss kar diya aur tracking bhi wahi atki hui hai."),
        ("My slot ended while I was waiting by the gate and the bag still had not arrived.", "Main gate pe wait kar raha tha, slot khatam ho gaya par bag ab tak nahi aaya."),
        ("Delivery arrived well after the scheduled time, so I had to change my evening plans.", "Delivery scheduled time ke kaafi baad aayi, mujhe shaam ka plan badalna pada."),
        ("The estimated arrival time kept moving and the rider eventually showed up much later.", "App me time baar baar badalta raha aur rider kaafi der se pahucha."),
        ("The app showed an arrival estimate that passed hours before the groceries reached me.", "App ka dikhaya hua time kab ka nikal chuka tha jab groceries mujhe mili."),
        ("The groceries reached the building long after the time window printed on my receipt.", "Receipt wala time bahut pehle nikal gaya tha, tab jaake groceries building tak pahuchi."),
    ),
    "missing_item": (
        ("Everything else was there, but one item on the receipt never made it into the bag.", "Baaki sab aa gaya, lekin receipt me jo item tha woh bag se gayab tha."),
        ("The bag was sealed when it arrived and a listed item was absent when I opened it.", "Bag sealed tha, kholne pe pata chala list ka ek item andar nahi tha."),
        ("I counted the groceries against the invoice and found one product missing.", "Invoice se saman milaya toh ek product kam nikla, bag do baar dekh liya."),
        ("Nothing was broken, but a product I paid for was omitted from the delivery.", "Kuch tuta nahi hai, par jo item maine pay kiya tha woh delivery mein aaya hi nahi."),
        ("A line on my invoice was marked fulfilled even though nothing for that line arrived.", "Invoice ki ek line fulfilled dikhi par us line ka saman bilkul nahi mila."),
        ("I unpacked both of the delivered bags and one billed product was in neither bag.", "Dono delivered bags khol ke dekhe, bill ka ek product kisi mein nahi nikla."),
    ),
    "damaged_item": (
        ("The product arrived crushed inside the bag and the packaging was wet.", "Product bag ke andar daba hua mila, bahar ki packing bhi gili thi."),
        ("I found a split seam and the contents had leaked onto the rest of the delivery.", "Packet ka kona phata tha aur uska saman baaki order par gir gaya."),
        ("The outer box looked fine, but the product inside was cracked when it arrived.", "Bahar ka box theek tha par andar ka product delivery ke time se crack tha."),
        ("The product seal was torn on arrival and I could see dirt inside the package.", "Delivery pe seal phati mili aur packet ke andar mitti nazar aa rahi thi."),
        ("One container was dented so badly that its lid was open before I took it out.", "Dabba itna dab gaya tha ki nikalne se pehle hi uska dhakkan khula tha."),
        ("I photographed the damaged packing and the unusable item as soon as the bag arrived.", "Bag aate hi maine tute packet aur kharab item ki photo le li."),
    ),
    "wrong_item": (
        ("There was a substitute in my bag that I never selected or approved.", "Bag mein koi doosra item bhej diya jo maine select ya approve nahi kiya tha."),
        ("The product label on what I received does not match the item I selected.", "Jo product mila uska label mere select kiye item se match nahi karta."),
        ("I ordered one variety and the bag contained a different variety altogether.", "Maine ek variety mangayi thi aur bag mein bilkul doosri variety daal di."),
        ("The delivered package was intact, but it contained a different product from my order.", "Packet sahi salamat tha, par andar order se alag product nikla."),
        ("The invoice lists what I chose and the label on the delivered product shows something else.", "Invoice par meri choice hai, par delivered product ke label par kuch aur likha hai."),
        ("The store packed an unapproved alternative while the app still shows the item I wanted.", "Store ne bina puche replacement pack kiya, app par abhi bhi mera chuna hua item hai."),
    ),
    "refund_status": (
        ("The refund was approved earlier and I want to know when the credit will show.", "Refund pehle approve ho gaya tha, ab bata do credit kab dikhega."),
        ("Support already raised a refund and I am following up on its current status.", "Support ne refund request pehle daal di thi, mujhe ab uska status chahiye."),
        ("I received a refund confirmation but have not seen the transaction in my account.", "Refund ka confirmation mila par account mein transaction ab tak nahi dikh raha."),
        ("There is already a refund in progress and my question is about its payout date.", "Refund process mein pehle se hai, mera sawal sirf payout date ke baare mein hai."),
        ("The refund screen shows it is pending and I am checking when it will finish.", "Refund screen abhi pending bol rahi hai, check karna hai kab complete hoga."),
        ("I am tracing the refund that was initiated previously and need its latest payment status.", "Pehle wala refund trace kar raha hoon, us payment ka latest status bata do."),
    ),
    "payment_issue": (
        ("The checkout failed on screen but the payment still went through at my bank.", "Checkout screen par fail aaya lekin bank se payment deduct ho gaya."),
        ("The app shows unpaid even though my bank confirmed the checkout transaction.", "App unpaid dikha rahi hai jabki bank ne checkout transaction confirm kar diya."),
        ("I saw a payment error during checkout and need help reconciling the amount charged.", "Checkout ke beech payment error tha, jo charge laga usko samajhne mein help chahiye."),
        ("The payment went through but the checkout page froze before it confirmed the order.", "Payment chala gaya par order confirm karne se pehle checkout page freeze ho gaya."),
        ("The billing screen did not recognize my transfer after the bank marked it complete.", "Bank ne transfer complete dikhaya phir bhi billing screen pe payment nahi maana gaya."),
        ("I was charged at checkout and the app gave me a transaction error instead of a confirmation.", "Checkout pe charge laga par app ne confirmation ki jagah transaction error de diya."),
    ),
    "cancel_order": (
        ("Please stop the order while it is still being packed. I need to cancel it.", "Abhi packing chal rahi hai, please order rok do. Mujhe ise cancel karna hai."),
        ("My plans changed and I want the store to cancel my order before it leaves.", "Mera plan badal gaya, dispatch se pehle store se order cancel karwa do."),
        ("I placed the order by mistake and want to cancel it before anyone dispatches it.", "Galti se order place ho gaya, koi dispatch kare usse pehle cancel karna hai."),
        ("Could you cancel the pending delivery? I will not be at the address to accept it.", "Pending delivery cancel kar doge? Main address par receive karne ke liye nahi rahunga."),
        ("Please withdraw the order that is queued for delivery because I no longer need it.", "Delivery queue wala order wapas le lo please, ab mujhe uski zarurat nahi hai."),
        ("I need to cancel the order before the rider collects the groceries from the store.", "Rider store se saman lene aaye uske pehle mujhe order cancel karwana hai."),
    ),
    "other": (
        ("Can you email me a copy of the invoice for my records?", "Kya mere records ke liye invoice ki copy email kar sakte ho?"),
        ("I would like to know where to change my saved phone number in the app.", "App mein saved phone number kahan change hota hai, bas woh bata do."),
        ("I am looking for the page in the app that lists the store's regular opening hours.", "App mein store ke regular opening hours wala page dhund raha hoon."),
        ("I need help finding my grocery receipts in the app so I can save them.", "App mein grocery receipts kahan hain? Mujhe unki copy save karni hai."),
        ("I only need directions to the screen that shows my saved delivery instructions.", "Mujhe bas woh screen dhundni hai jahan saved delivery instructions dikhte hain."),
        ("Could you explain where I can update the email address linked to the grocery app?", "Grocery app se linked email address kahan update karu, bata sakte ho?"),
    ),
}

FEELINGS = {
    "positive": (
        ("I appreciate the support team and I am glad they are helping me with this.", "Support wale kaafi helpful hain aur main unki help se khush hoon."),
        ("Thanks for being patient with me. I have felt well supported so far.", "Itne patience se help karne ke liye shukriya, ab tak ka support achha laga."),
        ("I have been happy with your service and appreciate you looking into this.", "Aapki service ka experience achha raha hai aur isko dekhne ke liye shukriya."),
    ),
    "neutral": (
        ("I am writing with the details so you can check the request in your system.", "System mein request check kar sako isliye main details likh raha hoon."),
        ("These are the details I have on hand. Please check the record from your side.", "Abhi mere paas itni hi details hain, apne end se record check kar lijiye."),
        ("I have written down the information I can see in the app for your reference.", "Reference ke liye jo information app mein dikhi woh maine likh di hai."),
    ),
    "negative": (
        ("I am frustrated that I have had to spend so much time dealing with this.", "Is chakkar mein itna time gaya ki main sach mein pareshaan ho gaya hoon."),
        ("This experience has been disappointing and I am unhappy with how it was handled.", "Is baar ka experience disappointing tha aur main handling se khush nahi hoon."),
        ("I am really irritated by this experience and want a clear response this time.", "Is experience se bahut irritate ho gaya hoon, is baar seedha jawab chahiye."),
    ),
}

CONTEXT = (
    (("I can check my screen again if you need more details from me.", "Aur details chahiye toh main screen phir se check kar sakta hoon."),
     ("I opened the app a few minutes ago to make sure I had the information right.", "Maine kuch minute pehle app khol ke details dobara dekh li thi."),
     ("A short update here in the support chat would be easiest for me.", "Isi support chat mein chhota update mil jaye toh mere liye aasaan rahega.")),
    (("I have kept this conversation open while I look for an update.", "Update dekhne ke liye maine yeh conversation khuli chhod rakhi hai."),
     ("I am available in this chat if any of this needs to be clarified.", "Kuch clear karna ho toh main isi chat mein available hoon."),
     ("An update in writing will help me keep track of the conversation.", "Likh ke update mile toh conversation ka track rakhna mere liye aasaan hoga.")),
    (("I wanted to write the details down while they were still fresh in my mind.", "Details abhi yaad hain isliye turant sab likh kar bhej raha hoon."),
     ("A message back through the app would let me see the update when I am free.", "App se jawab bhej do, free hoke main update dekh lunga."),
     ("You can reply here when you have had a chance to check the information.", "Information dekhne ka time mil jaye toh yahin par mujhe reply kar dena.")),
)

PRODUCTS = ("basmati rice", "oat milk", "paneer", "spinach", "bread rolls", "green apples",
            "curd", "ragi flour", "tomatoes", "toor dal", "garam masala", "orange juice",
            "cooking oil", "tea bags", "wheat flour", "green peas", "coconut water", "idli batter",
            "brown eggs", "lemon pickle", "peanut butter", "sesame seeds", "sweet corn", "cashews")
CITIES = ("Pune", "Nagpur", "Nashik", "Surat", "Indore", "Bengaluru", "Kochi", "Lucknow",
          "Jaipur", "Mysuru", "Patna", "Bhubaneswar", "Chennai", "Kolkata", "Ahmedabad", "Hyderabad",
          "Chandigarh", "Ranchi", "Dehradun", "Visakhapatnam", "Noida", "Thane", "Rajkot", "Kanpur")
SPLITS = ("train", "validation", "test")
GROUP_COUNTS = (75, 10, 10)


def entity_sentences(labels, hinglish, rng):
    style = int(hinglish)
    variants = {
        "order_id": (
            ("The order reference is {value}.", "Order reference {value} hai."),
            ("I have {value} saved as the order ID.", "Mere paas order ID {value} saved hai."),
            ("Please use {value} as the order number.", "Order number {value} use kar lena please."),
        ),
        "product_name": (
            ("The item I mean is {value}.", "Main {value} wale item ki baat kar raha hoon."),
            ("This is about the {value} from my basket.", "Yeh mere basket ke {value} ke baare mein hai."),
            ("The product on the order was {value}.", "Order par product {value} tha."),
        ),
        "city": (
            ("My delivery address is in {value}.", "Mera delivery address {value} mein hai."),
            ("I placed the order for delivery in {value}.", "Maine {value} mein delivery ke liye order kiya tha."),
            ("This request is for my order in {value}.", "Yeh request mere {value} wale order ke liye hai."),
        ),
        "amount_inr": (
            ("The amount I am referring to is ₹{value}.", "Jis amount ki baat hai woh ₹{value} hai."),
            ("The relevant amount is INR {value}.", "Is request ka amount INR {value} hai."),
            ("The amount shown there was Rs. {value}.", "Wahan amount Rs. {value} dikh raha tha."),
        ),
    }
    sentences = []
    for field, templates in variants.items():
        value = labels[field]
        if value is None:
            continue
        if field == "amount_inr":
            value = f"{value:,.2f}".rstrip("0").rstrip(".")
        sentences.append(rng.choice(templates)[style].format(value=value))
    rng.shuffle(sentences)
    return sentences


def make_split(split_index, rng):
    split = SPLITS[split_index]
    prefixes = ("TR", "VA", "TE")
    intents = list(SCENARIOS)
    records = []
    for group in range(GROUP_COUNTS[split_index]):
        intent = intents[(group + split_index * 3) % len(intents)]
        variant = (group // len(intents)) % 4 if split == "train" else 3 + split_index
        mixed_slots = set(rng.sample(range(20), 8))
        for offset in range(20):
            hinglish = offset in mixed_slots
            serial = group * 20 + offset + 1
            sentiment = tuple(FEELINGS)[(group + offset) % 3]
            order_number = f"{prefixes[split_index]}-{rng.randrange(1000, 9999)}-{serial:04}"
            product = rng.choice(PRODUCTS)
            city = rng.choice(CITIES)
            number = rng.randrange(49, 5300)
            amount = number + rng.choice((0, .25, .5, .75))
            labels = {
                "intent": intent,
                "sentiment": sentiment,
                "order_id": order_number if rng.random() < .77 else None,
                "product_name": product if rng.random() < .72 else None,
                "city": city if rng.random() < .66 else None,
                "amount_inr": amount if rng.random() < .56 else None,
            }
            messages = [
                SCENARIOS[intent][variant][int(hinglish)],
                *entity_sentences(labels, hinglish, rng),
                FEELINGS[sentiment][split_index][int(hinglish)],
                rng.choice(CONTEXT[split_index])[int(hinglish)],
            ]
            if not any(labels[key] is not None for key in FIELDS[2:]):
                messages.append(("I sent another note earlier this afternoon." if not hinglish
                                 else "Maine aaj dopahar ek aur message bheja tha."))
                if offset % 2:
                    messages.reverse()
            message = " ".join(messages)
            if not 30 <= len(WORD.findall(message)) <= 120:
                raise ValueError(f"Invalid length in {split}/{serial}")
            records.append({
                "row": {"id": f"{prefixes[split_index]}-{serial:04}", "input": message, "output": labels},
                "split": split,
                "family": f"{intent}-{variant}",
                "hinglish": hinglish,
            })
    rng.shuffle(records)
    return records


def select_review(batches, rng):
    """Sample 112 rows across split, intent, language and sentiment."""
    selected = []
    for split, count in zip(SPLITS, (5, 1, 1)):
        for intent in SCENARIOS:
            for hinglish in (False, True):
                candidates = [
                    item for item in batches[split]
                    if item["row"]["output"]["intent"] == intent and item["hinglish"] == hinglish
                ]
                rng.shuffle(candidates)
                sentiments = tuple(FEELINGS)
                for index in range(count):
                    sentiment = sentiments[(list(SCENARIOS).index(intent) + index + int(hinglish)) % 3]
                    pool = [item for item in candidates if item["row"]["output"]["sentiment"] == sentiment]
                    if not pool:
                        pool = candidates
                    item = max(pool, key=lambda row: sum(value is None for value in row["row"]["output"].values())) if index == 0 else pool[0]
                    candidates.remove(item)
                    selected.append(item)
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--review", type=Path, default=Path(__file__).parent / "review")
    args = parser.parse_args()
    if (args.data / "SHA256SUMS").exists():
        parser.error("The output location contains a frozen dataset. Use a separate directory.")
    rng = random.Random(args.seed)
    batches = {split: make_split(index, rng) for index, split in enumerate(SPLITS)}
    rows = {split: [item["row"] for item in batch] for split, batch in batches.items()}
    metadata = {item["row"]["id"]: {k: v for k, v in item.items() if k != "row"}
                for batch in batches.values() for item in batch}
    stats = audit(rows, metadata)
    args.data.mkdir(parents=True, exist_ok=True)
    args.review.mkdir(parents=True, exist_ok=True)
    for split, records in rows.items():
        write_jsonl(args.data / f"{split}.jsonl", records)
    (args.review / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (args.review / "dataset_statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    write_jsonl(args.review / "review_samples.jsonl", select_review(batches, rng))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
