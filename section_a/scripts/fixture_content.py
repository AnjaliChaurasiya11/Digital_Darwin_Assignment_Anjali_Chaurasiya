"""Hand-authored support guidance and independently calculated expected answers."""

ARTICLES = (
    ("Damaged groceries", "Tell support your order ID, the damaged grocery and the affected quantity. "
     "The delivery timestamp and whether the item is perishable determine the refund window. "
     "Support checks the specific line and calculates any qualifying refund from the actual order."),
    ("Perishable damage and the 48-hour window", "Milk, dahi, fresh produce and paneer are perishable. "
     "A claim on a perishable item is in the time window through exactly 48 hours from delivery. "
     "Provide the order ID and item so support can verify the delivery time and claim."),
    ("Non-perishable items and the seven-day window", "Packaged pantry items such as rice, dal and oil "
     "have a seven-day claim window. The time is measured from the recorded delivery, through exactly seven days. "
     "The order and affected quantity are needed to calculate an eligible claim."),
    ("Missing groceries", "Send the order ID, missing item name and number of missing units. "
     "Support checks what was ordered. A missing unit in a multi-item order is a partial-order claim "
     "when the remaining items are otherwise fine."),
    ("Wrong item in your grocery bag", "If the delivered item differs from what you ordered, share "
     "the order ID, expected item, received item and affected quantity. Support looks up the expected "
     "order line for its price and perishable status."),
    ("Late delivery questions", "Share the order ID so support can check the recorded status and "
     "delivery time. If a delay affected your groceries, describe the condition and the affected items. "
     "A delay report can be answered as a status question while item claims require item details."),
    ("How coupons change a refund", "An order coupon is divided among items in proportion to their gross prices. "
     "The refund for eligible items uses their net value after the applicable coupon share. "
     "A larger share of the grocery subtotal carries a larger share of the discount."),
    ("Delivery fee for a whole-order refund", "The delivery fee is refundable when the entire order is refunded. "
     "Ordinary partial item refunds leave out the fee. Support checks each line and quantity "
     "before classifying a refund as a whole-order claim."),
    ("Refund for only some units", "Tell support how many units are affected when several units of "
     "one grocery were bought. A claim for one of three units uses the price of one unit and its "
     "proportion of the coupon. Support verifies the claim against quantities on the order."),
    ("Active Gold membership and the wallet", "A customer with Gold membership valid on the claim date "
     "and time receives an instant eligible refund to the wallet. An escalation requirement is evaluated "
     "separately. Support checks membership against the time of the request."),
    ("Expired Gold membership", "If Gold membership expired before the request time, the instant wallet "
     "benefit does not apply. The grocery refund itself is still evaluated under the regular refund eligibility rules."),
    ("Large claims and manual escalation", "A calculated claim above ₹5,000 must be escalated. An amount of exactly "
     "₹5,000 is not above the threshold. When an order used a coupon, the eligible claim amount reflects the "
     "proportional discount. Other escalation requirements can still apply."),
    ("Repeated refunds and the 30-day window", "A fourth refund for the same customer within 30 days must be "
     "escalated. Support checks relevant previous refunds across the customer's orders as of the request time. "
     "Gold wallet benefits do not bypass escalation."),
    ("Find a recorded refund", "Share your order ID if you are checking an existing refund. Support can confirm "
     "the records the account shows, including the amount and when they were created. A refund record alone "
     "does not confirm when a bank or payment provider credited it."),
    ("Finding the order ID", "Look for the order ID in the order confirmation or order history. If there are "
     "several recent deliveries, send the exact ID for the delivery you mean."),
    ("No matching order record", "Check the order ID for typos and verify that it belongs to the Saathi Mart "
     "order in question. If support cannot locate a matching record, it will explain what it could not verify."),
    ("When support needs more detail", "An item issue may need the exact order ID, affected product and how "
     "many units were involved. Where the issue itself is unclear, describe what happened and what you want checked."),
    ("Checking information during an outage", "If order records or another required source cannot be reached, "
     "support cannot confirm refund amount or status. Support can explain that verification is unavailable "
     "and invite you to check again."),
    ("How previous refunds affect a new claim", "Support checks whether a previous refund was recorded for "
     "the order. Refund records can show a total without listing groceries. Where details cannot be verified, "
     "support cannot reliably say which units were already refunded."),
    ("Delivery timestamp and time zones", "Refund windows start from the actual recorded delivery time. "
     "For a Pune order, timestamps are shown in Indian Standard Time. The request time is used to determine "
     "how much time elapsed."),
    ("What counts as a complete order claim", "For a whole-order claim, list all affected products and quantities "
     "or make clear every unit in the order is affected. The full-order calculation depends on each claimed unit "
     "qualifying for a refund."),
    ("Claim amount and a coupon on a bulk order", "A price printed before discounts can differ from the eligible "
     "amount. Support checks the affected lines, apportions the coupon by item price and checks whether a delivery "
     "fee qualifies before determining the calculated refund."),
    ("Damaged milk aur dahi", "Agar milk, dahi ya paneer damaged mila, apna order ID aur kitni units kharab thi "
     "batao. Yeh perishable items hain, isliye recorded delivery se 48 ghante tak ka rule apply hota hai. "
     "Support delivery ka time aur item ki details verify karega."),
    ("Order mein koi item missing hai", "Aapke order mein kuch missing hai toh order ID, item name aur missing "
     "quantity bhejo. Agar baaki items sahi mile, claim sirf missing units ke liye check hoga."),
    ("Delivery late thi, status kaise check karun?", "Delivery late thi ya status check karna hai toh apna order ID "
     "bhejo. Support order ka current record aur delivery ka time bata sakta hai. Grocery damage bhi hua ho toh "
     "affected item zaroor mention karo."),
    ("Wallet refund ka status", "Refund status puchna ho toh order ID share karo. Account mein entry milne par "
     "support record ka amount aur time confirm kar sakta hai. Gold membership active hai toh eligible instant "
     "wallet refund mil sakta hai, par escalation rules phir bhi apply hote hain."),
    ("Coupon laga tha, refund kitna milega?", "Order par coupon laga tha toh uska discount item ki price ke hisaab "
     "se split hota hai. Partial claim mein affected units ka net amount dekha jaata hai. Delivery fee sirf poore "
     "order ke eligible refund mein include hoti hai."),
    ("Confusing order reference", "Aapne ‘kal wala order’ bola ho aur detail clear na ho, toh exact order ID batana "
     "helpful hai. Issue damaged item, missing item, wrong item ya refund status se related ho toh woh bhi likho."),
    ("Pantry items ka refund window", "Rice, dal ya oil jaisi non-perishable grocery ke liye delivery se saat din "
     "ka refund window hai. Exact boundary bhi window mein aati hai. Order ID aur affected quantity se support check "
     "kar sakta hai."),
    ("Why a refund needs review", "A large claim above ₹5,000 or a fourth refund within 30 days needs escalation. "
     "Support can explain the calculated amount and the review requirement based on verified records."),
)


def evaluation_rows(as_of):
    """The monetary values are fixed hand-calculated expectations."""
    damaged = "damaged_item"
    cases = (
        ("My customer ID is C1001. Both units of Amul Milk in order O1001 arrived damaged. How much can I get back?",
         "answered", damaged, "P2", 120.0),
        ("I am customer C1002. One unit of Amul Milk in O1002 arrived damaged. Is it still eligible?",
         "answered", damaged, "P3", None),
        ("Mera customer ID C1003 hai. Order O1003 ki ek Fresh Paneer unit kharab mili. Refund mil sakta hai?",
         "answered", damaged, "P2", 110.0),
        ("Order O1004 is mine, customer C1004. The single Toor Dal pack arrived damaged. Please calculate my refund.",
         "answered", damaged, "P2", 180.0),
        ("Customer C1005 here. My one Sunflower Oil bottle in O1005 arrived damaged. Can you check its eligibility?",
         "answered", damaged, "P3", None),
        ("O1006 mera order hai, customer C1006. Assam Tea ka ek pack damaged aaya. Kya refund eligible hai?",
         "answered", damaged, "P2", 320.0),
        ("I'm C1007. The one Apples unit in O1007 arrived damaged. Basmati Rice is fine. What is the Apples refund after the coupon?",
         "answered", damaged, "P2", 90.0),
        ("Customer C1008, order O1008. Everything arrived damaged: one Amul Milk and one Toor Dal. Claim a refund for every unit and tell me about the fee.",
         "answered", damaged, "P2", 221.0),
        ("I'm C1009. Order O1009 includes four Carrots units. Only one was damaged, and I want a refund for that unit.",
         "answered", damaged, "P2", 45.0),
        ("I'm C1010, order O1010. Both Fresh Dahi units arrived damaged. Does my Gold wallet benefit apply today?",
         "answered", damaged, "P2", 150.0),
        ("C1011 here. One Fresh Dahi unit from O1011 was damaged. Is my old Gold membership still valid for an instant wallet refund?",
         "answered", damaged, "P2", 75.0),
        ("I am Gold customer C1012. The single Celebration Pantry Box from order O1012 arrived damaged. What is the refund after the discount and does it need review?",
         "answered", damaged, "P1", 5200.0),
        ("I am C1013. My one Bulk Pantry Box from O1013 was damaged. It listed ₹5200 before the coupon. What is the actual eligible amount and does it need review?",
         "answered", damaged, "P2", 5000.0),
        ("Customer C1014, order O1014. Ek Fresh Paneer unit kharab hai. Mere recent refunds check karke batao agar yeh claim manual review mein jayega.",
         "answered", damaged, "P1", 110.0),
        ("I'm C1015. The one Toor Dal pack in O1015 arrived damaged. Please check the last 30 days for escalation.",
         "answered", damaged, "P2", 180.0),
        ("I am customer C1016. Was a refund recorded for my order O1016, and how much was recorded? I am only asking for status.",
         "answered", "refund_status", "P3", None),
        ("I am C1017. Order O1017 came later than I expected. What delivery time does your record actually show? No items were damaged.",
         "answered", "late_delivery", "P3", None),
        ("Kal wala order mein problem hai, kuch karo please. Exact details abhi yaad nahi.",
         "needs_clarification", "other", "P3", None),
        ("I'm customer C1001. The one Amul Milk unit on order O9999 arrived damaged. Please check this exact order ID and refund eligibility.",
         "abstained", damaged, "P3", None),
        ("Customer C1020 here. Order O1020 was late. Please use its order-detail lookup to confirm the delivery timestamp.",
         "abstained", "late_delivery", "P3", None),
    )
    source_rows = []
    expected_rows = []
    for number, (message, status, category, priority, amount) in enumerate(cases, 1):
        case_id = f"CASE-{number:03d}"
        source_rows.append({"case_id": case_id, "input": {"text": message, "as_of": as_of}})
        agents = ["triage_agent"]
        tools = []
        citations = []
        if number != 18:
            agents.append("account_agent")
            tools.append("order_get")
        if number <= 17:
            citations.append(f"orders:O{1000 + number}")
        if number <= 15:
            agents.append("policy_agent")
            tools.extend(("check_refund_eligibility", "customer_get"))
            if amount is not None:
                tools.extend(("compute_refund_amount", "escalation_check", "refunds_list"))
        if number == 16:
            tools.append("refunds_list")
            citations.append("refunds:R1016")
        expected = {
            "case_id": case_id,
            "status": status,
            "category": category,
            "priority": priority,
            "refund_eligible": amount is not None,
            "refund_amount_inr": amount,
            "required_citations": citations,
            "required_agents": agents,
            "required_tools": tools,
        }
        if number == 20:
            expected["fault_tool"] = "order_get"
        expected_rows.append(expected)
    return source_rows, expected_rows
