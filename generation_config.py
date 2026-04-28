import os
import re
import time
import json
import random
import openai
from openai import OpenAI

# --- Constants ---
BATCH_SIZE = 10
RANDOM_SEED = 42
SOURCE_DATASET = "synthetic_llm"
RECEIVER = "user@example.com"

# --- API client ---
client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

# ---------------------------------------------------------------------------
# Real examples — embedded from the actual dataset
# ---------------------------------------------------------------------------

REAL_PHISHING_EXAMPLES = [
    {
        "header": "Unrecognized login attempt – account verification needed",
        "sender": "alerts@secure-paypal-center.com",
        "receiver": "user@example.com",
        "url": "http://185.220.101.45/paypal/review?auth=PP-441028",
        "body": (
            "We noticed a login attempt to your PayPal account from a device that has not been used before.\n\n"
            "Location detected: Warsaw, Poland\n"
            "Time: April 15, 02:37 CET\n\n"
            "For your protection, certain account features have been limited until this activity is verified.\n\n"
            "Use the link below to review the login attempt:\n"
            "http://185.220.101.45/paypal/review?auth=PP-441028\n\n"
            "If you do not complete this step, your account may remain restricted."
        ),
        "classifier": "1",
    },
    {
        "header": "Office365 password expiration notice – immediate action required",
        "sender": "admin@off1ce365-supportservices.com",
        "receiver": "user@example.com",
        "url": "http://185.220.101.45/o365/reset?user=EMP-22091",
        "body": (
            "Your Office365 password is scheduled to expire today as part of your organization's security compliance policy.\n\n"
            "If your password is not updated before expiration, access to Outlook, Teams, and SharePoint will be interrupted.\n\n"
            "To prevent disruption, please update your password using the link below:\n"
            "http://185.220.101.45/o365/reset?user=EMP-22091\n\n"
            "IT Support Services"
        ),
        "classifier": "1",
    },
    {
        "header": "Tax refund pending – confirm banking details",
        "sender": "refunds@skat-notifications.org",
        "receiver": "user@example.com",
        "url": "https://skat-notifications.org/refund/process?id=SK-552901",
        "body": (
            "A review of your recent tax filing indicates that you are eligible for a refund that has not yet been processed.\n\n"
            "Our system was unable to complete the transfer due to missing or incorrect banking information. "
            "To avoid delays, we require you to confirm your details.\n\n"
            "Please access the secure refund portal below:\n"
            "https://skat-notifications.org/refund/process?id=SK-552901\n\n"
            "Refunds not confirmed within 5 business days may be returned to the general treasury."
        ),
        "classifier": "1",
    },
    {
        "header": "Payroll update required – direct deposit on hold",
        "sender": "hr-payroll@workforce-updateportal.com",
        "receiver": "user@example.com",
        "url": "http://185.220.101.45/payroll/update?emp=HR-55201",
        "body": (
            "Our payroll system detected an inconsistency in your direct deposit information during the latest processing cycle.\n\n"
            "As a result, your upcoming salary payment has been placed on hold until the issue is resolved.\n\n"
            "To avoid delays in payment, please review and update your information here:\n"
            "http://185.220.101.45/payroll/update?emp=HR-55201"
        ),
        "classifier": "1",
    },
    {
        "header": "Important: MobilePay account temporarily locked – verify now",
        "sender": "security@mobilepay-supportcenter.net",
        "receiver": "user@example.com",
        "url": "https://mobilepay-supportcenter.net/verify/account?id=MP-662301",
        "body": (
            "We detected an issue during a recent transaction attempt on your MobilePay account, "
            "which triggered a temporary security lock.\n\n"
            "This restriction may prevent you from sending or receiving payments until the verification process is completed.\n\n"
            "To restore access, please confirm your details using the secure link below:\n"
            "https://mobilepay-supportcenter.net/verify/account?id=MP-662301"
        ),
        "classifier": "1",
    },
    {
        "header": "DHL Express shipment delayed – customs fee required",
        "sender": "customs@dhl-clearancehub.com",
        "receiver": "user@example.com",
        "url": "http://45.33.32.156/dhl/pay?ref=DH-552801",
        "body": (
            "Your DHL Express shipment is currently held at customs pending payment of a required clearance fee.\n\n"
            "To proceed with delivery, the outstanding amount must be settled and shipment details confirmed.\n\n"
            "You can complete this process using the secure link below:\n"
            "http://45.33.32.156/dhl/pay?ref=DH-552801\n\n"
            "Failure to respond may result in additional storage fees or return of the shipment.\n\n"
            "DHL Customs Clearance\n"
            "Reference: DH-552801"
        ),
        "classifier": "1",
    },
    {
        "header": "Binance withdrawal blocked – confirm account activity",
        "sender": "security@binance-accountreview.io",
        "receiver": "user@example.com",
        "url": "http://45.33.32.156/binance/review?case=BN-771992",
        "body": (
            "A withdrawal attempt from your Binance account has been temporarily blocked due to unusual activity.\n\n"
            "To protect your assets, we require confirmation of this transaction before it can be processed.\n\n"
            "Please review and confirm your account activity using the link below:\n"
            "http://45.33.32.156/binance/review?case=BN-771992\n\n"
            "Binance Security Team\n"
            "Case Ref: BN-771992"
        ),
        "classifier": "1",
    },
    {
        "header": "Urgent: Your SEPA transfer was blocked – confirm now",
        "sender": "alerts@eubank-securepayments.net",
        "receiver": "user@example.com",
        "url": "http://45.33.32.156/sepa/verify?ref=SE-884201",
        "body": (
            "A SEPA transfer initiated from your account has been temporarily blocked due to a compliance verification issue.\n\n"
            "This may affect pending payments and scheduled transfers. "
            "Our system requires confirmation before the transaction can proceed.\n\n"
            "To avoid cancellation, please review and verify the transfer details using the link below:\n"
            "http://45.33.32.156/sepa/verify?ref=SE-884201\n\n"
            "If no action is taken within 24 hours, the transfer will be canceled."
        ),
        "classifier": "1",
    },
]

REAL_HAM_EXAMPLES = [
    {
        "header": "Dinner plans this week",
        "sender": "lucas.mikkelsen@gmail.com",
        "receiver": "user@example.com",
        "url": "https://www.tripadvisor.com/Restaurant_Review-g189541-d9876543",
        "body": (
            "Hey,\n\n"
            "It's been a while since we last caught up. Want to grab dinner sometime this week?\n\n"
            "I found this place that looks pretty good:\n"
            "https://www.tripadvisor.com/Restaurant_Review-g189541-d9876543\n\n"
            "Let me know what day works for you.\n\n"
            "Lucas"
        ),
        "classifier": "0",
    },
    {
        "header": "Your Saxo Cinema booking confirmation",
        "sender": "booking@saxobio.dk",
        "receiver": "user@example.com",
        "url": "https://www.saxobio.dk/bookings/SB-441982",
        "body": (
            "Hello,\n\n"
            "Your tickets have been booked successfully.\n\n"
            "Booking reference: SB-441982\n"
            "Showtime: April 19, 2026 at 20:15\n"
            "Seats: Row G, Seats 11-12\n\n"
            "You can view your booking details here:\n"
            "https://www.saxobio.dk/bookings/SB-441982\n\n"
            "Thank you,\n"
            "Saxo Cinema"
        ),
        "classifier": "0",
    },
    {
        "header": "Confirmation of your eye exam appointment",
        "sender": "booking@visioncareklinik.dk",
        "receiver": "user@example.com",
        "url": "https://visioncareklinik.dk/patient/bookings/VC-44126",
        "body": (
            "Dear Casper,\n\n"
            "Your eye examination has been booked successfully.\n\n"
            "Reference: VC-44126\n"
            "Date: April 27, 2026\n"
            "Time: 16:10\n"
            "Location: Falkoner Alle 21, 2000 Frederiksberg\n\n"
            "You can review or change the appointment here:\n"
            "https://visioncareklinik.dk/patient/bookings/VC-44126\n\n"
            "Kind regards,\n"
            "Sara Lund\n"
            "Reception\n"
            "VisionCare Klinik"
        ),
        "classifier": "0",
    },
    {
        "header": "Updated timeline for the office renovation",
        "sender": "mette.skov@northharborinteriors.dk",
        "receiver": "user@example.com",
        "url": "https://portal.northharborinteriors.dk/projects/office-renovation/timeline-april",
        "body": (
            "Hi,\n\n"
            "I've uploaded the revised renovation timeline after the contractor confirmed the new delivery dates "
            "for lighting and flooring.\n\n"
            "You can review the latest version here:\n"
            "https://portal.northharborinteriors.dk/projects/office-renovation/timeline-april\n\n"
            "Please let me know if the move-in week still works from your side.\n\n"
            "Best,\n"
            "Mette Skov\n"
            "Project Coordinator"
        ),
        "classifier": "0",
    },
    {
        "header": "Confirmation of payment plan update",
        "sender": "kundeservice@studyplus.dk",
        "receiver": "user@example.com",
        "url": "https://studyplus.dk/student/account/payments/SP-21847",
        "body": (
            "Dear Casper,\n\n"
            "Your payment plan has been updated successfully in our system.\n\n"
            "Agreement number: SP-21847\n"
            "New monthly amount: 425.00 DKK\n"
            "Next payment date: May 1, 2026\n\n"
            "You can review the details here:\n"
            "https://studyplus.dk/student/account/payments/SP-21847\n\n"
            "Kind regards,\n"
            "Mads Ravn\n"
            "Customer Support\n"
            "StudyPlus"
        ),
        "classifier": "0",
    },
    {
        "header": "New files added to the shared campaign workspace",
        "sender": "notifications@collabstack.app",
        "receiver": "user@example.com",
        "url": "https://collabstack.app/spaces/spring-campaign-q2/files/recent",
        "body": (
            "The shared workspace 'Spring Campaign Q2' has been updated with new files.\n\n"
            "Files added: 6\n"
            "Latest upload: paid_social_copy_v3.docx\n"
            "Uploaded by: Cecilie Damgaard\n"
            "Time: 14:37 CET\n\n"
            "You can open the workspace here:\n"
            "https://collabstack.app/spaces/spring-campaign-q2/files/recent"
        ),
        "classifier": "0",
    },
    {
        "header": "Your order #8871542 from Elgiganten has shipped",
        "sender": "updates@elgiganten.dk",
        "receiver": "user@example.com",
        "url": "https://www.elgiganten.dk/order-status/8871542",
        "body": (
            "Hello,\n\n"
            "Your order has now been shipped from our warehouse.\n\n"
            "Order number: 8871542\n"
            "Carrier: Bring\n"
            "Estimated delivery: April 19, 2026\n"
            "Delivery method: Home delivery\n\n"
            "You can follow the shipment here:\n"
            "https://www.elgiganten.dk/order-status/8871542\n\n"
            "Thank you for shopping with Elgiganten."
        ),
        "classifier": "0",
    },
    {
        "header": "Your foodora order has been delivered",
        "sender": "no-reply@foodora.dk",
        "receiver": "user@example.com",
        "url": "https://www.foodora.dk/orders/9921745",
        "body": (
            "Hello,\n\n"
            "Your recent order from 'Green Bowl Kitchen' has been delivered.\n\n"
            "Order number: 9921745\n"
            "Delivered at: 18:42\n\n"
            "You can view your receipt or reorder here:\n"
            "https://www.foodora.dk/orders/9921745\n\n"
            "Enjoy your meal,\n"
            "foodora"
        ),
        "classifier": "0",
    },
]

# ---------------------------------------------------------------------------
# Phishing scenarios — 10 attack types, 9 attributes each
# ---------------------------------------------------------------------------

PHISHING_SCENARIOS = [
    {
        "strategy": "Credential harvesting via spoofed bank or payment service",
        "sender_type": "Spoofed financial institution",
        "urgency": "High — account access will be restricted within 24 hours",
        "target": "Online banking or PayPal user",
        "url_hint": "IP-based URL or hyphenated domain closely mimicking a legitimate bank",
        "linguistic_cues": "Formal banking language, security alert framing, passive voice, reference numbers",
        "sophistication": "polished",
        "personalization": "semi-targeted",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "strategy": "IT helpdesk or corporate impersonation",
        "sender_type": "Spoofed internal IT department or Microsoft support",
        "urgency": "High — password expires today, service access will be interrupted",
        "target": "Corporate employee",
        "url_hint": "Subdomain spoofing the company name with /reset or /support path",
        "linguistic_cues": "IT jargon, compliance policy framing, helpdesk-style signature block",
        "sophistication": "polished",
        "personalization": "generic",
        "locale": "US",
        "length_hint": "moderate",
    },
    {
        "strategy": "Invoice or vendor payment fraud",
        "sender_type": "Spoofed supplier or finance department",
        "urgency": "Medium — invoice overdue, account details need updating to release payment",
        "target": "Finance or accounts payable employee",
        "url_hint": "Lookalike supplier domain with an invoice reference number in the URL path",
        "linguistic_cues": "Business formal register, invoice reference numbers, payment deadline framing",
        "sophistication": "polished",
        "personalization": "semi-targeted",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "strategy": "Package or parcel delivery scam",
        "sender_type": "Spoofed courier or postal service",
        "urgency": "High — delivery failed or customs clearance fee must be paid immediately",
        "target": "Online shopper expecting a delivery",
        "url_hint": "Raw IP address or courier brand with subtle misspelling and a /track or /pay path",
        "linguistic_cues": "Logistics language, tracking reference number, small fee urgency",
        "sophistication": "average",
        "personalization": "semi-targeted",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "strategy": "CEO or executive impersonation (BEC)",
        "sender_type": "Spoofed CEO or senior executive email address",
        "urgency": "High — urgent confidential task must be completed before end of business",
        "target": "Finance or HR employee",
        "url_hint": "Link to a spoofed secure document portal or internal-looking file-sharing page",
        "linguistic_cues": "Short and authoritative, confidentiality request, name-drops recipient, no pleasantries",
        "sophistication": "polished",
        "personalization": "named",
        "locale": "US",
        "length_hint": "brief",
    },
    {
        "strategy": "Government or tax authority scam",
        "sender_type": "Spoofed tax authority or government agency",
        "urgency": "High — legal action or financial penalty if the case is not resolved promptly",
        "target": "Taxpayer or citizen",
        "url_hint": "Government-lookalike domain with /refund or /case reference in the path",
        "linguistic_cues": "Bureaucratic and legalistic register, deadline warnings, case ID references",
        "sophistication": "average",
        "personalization": "semi-targeted",
        "locale": "Nordic/Danish",
        "length_hint": "detailed",
    },
    {
        "strategy": "Cryptocurrency account security alert",
        "sender_type": "Spoofed cryptocurrency exchange",
        "urgency": "High — withdrawal blocked or account compromise suspected",
        "target": "Cryptocurrency trader",
        "url_hint": "Crypto exchange lookalike domain with /review or /case path and a case reference",
        "linguistic_cues": "Security alert language, asset protection framing, case reference numbers",
        "sophistication": "polished",
        "personalization": "semi-targeted",
        "locale": "generic European",
        "length_hint": "moderate",
    },
    {
        "strategy": "Friend or family impersonation — urgent financial distress",
        "sender_type": "Personal Gmail or Outlook address mimicking a known contact",
        "urgency": "High — friend or family member claims to be stranded, robbed, or in an emergency",
        "target": "Anyone with close personal contacts",
        "url_hint": "Link to a payment portal, money transfer page, or 'secure send' form",
        "linguistic_cues": "Casual and personal tone, uses first name, emotional distress framing, asks for secrecy",
        "sophistication": "average",
        "personalization": "named",
        "locale": "generic European",
        "length_hint": "moderate",
    },
    {
        "strategy": "Colleague or peer impersonation — shared document or internal request",
        "sender_type": "Spoofed coworker personal or work email address",
        "urgency": "Medium — quick favour needed before a meeting or deadline",
        "target": "Office worker or team member",
        "url_hint": "Link to a fake Google Docs, OneDrive, or internal portal page asking for login",
        "linguistic_cues": "Conversational and collegial tone, references shared projects or team context, low pressure",
        "sophistication": "polished",
        "personalization": "named",
        "locale": "generic European",
        "length_hint": "brief",
    },
    {
        "strategy": "Fake recruiter or LinkedIn contact — job opportunity social engineering",
        "sender_type": "Fake recruiter using a plausible professional email or LinkedIn message",
        "urgency": "Medium — role is being filled quickly, application window is short",
        "target": "Job seeker or working professional",
        "url_hint": "Link to a fake job application form, portfolio submission page, or document to review",
        "linguistic_cues": "Enthusiastic and flattering professional tone, references the target's background, calls to action framed as opportunity",
        "sophistication": "polished",
        "personalization": "named",
        "locale": "US",
        "length_hint": "detailed",
    },
]

# ---------------------------------------------------------------------------
# Ham scenarios — 20 legitimate email types, 7 attributes each
# ---------------------------------------------------------------------------

HAM_SCENARIOS = [
    {
        "type": "Internal work project update",
        "domain": "Corporate company domain",
        "tone": "Professional and collaborative",
        "sender_relationship": "colleague",
        "formality": "semi-formal",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "HR announcement",
        "domain": "Corporate HR department domain",
        "tone": "Formal and informative",
        "sender_relationship": "manager",
        "formality": "formal",
        "locale": "Nordic/Danish",
        "length_hint": "detailed",
    },
    {
        "type": "Newsletter",
        "domain": "Media outlet or company newsletter domain",
        "tone": "Engaging and informative",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "UK",
        "length_hint": "detailed",
    },
    {
        "type": "E-commerce order confirmation",
        "domain": "Retail or e-commerce domain",
        "tone": "Friendly and transactional",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "type": "Shipping notification",
        "domain": "Courier or e-commerce domain",
        "tone": "Neutral and informative",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "type": "Friend sharing exciting personal news",
        "domain": "Personal email provider such as gmail.com or outlook.com",
        "tone": "Excited, warm, and personal",
        "sender_relationship": "close friend",
        "formality": "very casual",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "Calendar invite",
        "domain": "Corporate or personal email domain",
        "tone": "Direct and practical",
        "sender_relationship": "colleague",
        "formality": "semi-formal",
        "locale": "generic European",
        "length_hint": "moderate",
    },
    {
        "type": "Software update notice",
        "domain": "Software vendor or IT department domain",
        "tone": "Technical and informative",
        "sender_relationship": "automated service",
        "formality": "formal",
        "locale": "US",
        "length_hint": "detailed",
    },
    {
        "type": "Family member organizing a gathering or event",
        "domain": "Personal email provider such as gmail.com or outlook.com",
        "tone": "Warm, practical, and family-oriented",
        "sender_relationship": "family",
        "formality": "very casual",
        "locale": "Nordic/Danish",
        "length_hint": "detailed",
    },
    {
        "type": "Bank statement notification",
        "domain": "Retail bank domain",
        "tone": "Formal and neutral",
        "sender_relationship": "automated service",
        "formality": "formal",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "type": "Travel booking confirmation",
        "domain": "Travel agency or airline domain",
        "tone": "Friendly and detailed",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "Personal email from friend or family",
        "domain": "Personal email provider such as gmail.com or outlook.com",
        "tone": "Casual and warm",
        "sender_relationship": "close friend",
        "formality": "very casual",
        "locale": "Nordic/Danish",
        "length_hint": "detailed",
    },
    {
        "type": "Project management notification",
        "domain": "Project management tool domain such as linear.app or asana.com",
        "tone": "Concise and action-oriented",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "US",
        "length_hint": "moderate",
    },
    {
        "type": "Customer support reply",
        "domain": "Business or service support domain",
        "tone": "Helpful and professional",
        "sender_relationship": "business contact",
        "formality": "semi-formal",
        "locale": "UK",
        "length_hint": "detailed",
    },
    {
        "type": "Invoice from known supplier",
        "domain": "Supplier or vendor domain",
        "tone": "Formal and precise",
        "sender_relationship": "business contact",
        "formality": "formal",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "Appointment reminder",
        "domain": "Healthcare clinic or service provider domain",
        "tone": "Friendly and informative",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "Nordic/Danish",
        "length_hint": "moderate",
    },
    {
        "type": "University communication",
        "domain": "University or academic institution domain",
        "tone": "Formal and informative",
        "sender_relationship": "manager",
        "formality": "formal",
        "locale": "UK",
        "length_hint": "detailed",
    },
    {
        "type": "Old friend reconnecting after a long time apart",
        "domain": "Personal email provider such as gmail.com or outlook.com",
        "tone": "Nostalgic, warm, and slightly uncertain",
        "sender_relationship": "close friend",
        "formality": "very casual",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "Event registration confirmation",
        "domain": "Event platform or company domain",
        "tone": "Enthusiastic and welcoming",
        "sender_relationship": "automated service",
        "formality": "semi-formal",
        "locale": "generic European",
        "length_hint": "detailed",
    },
    {
        "type": "Friend asking for advice or a personal recommendation",
        "domain": "Personal email provider such as gmail.com or outlook.com",
        "tone": "Casual, curious, and conversational",
        "sender_relationship": "close friend",
        "formality": "very casual",
        "locale": "generic European",
        "length_hint": "detailed",
    },
]

# ---------------------------------------------------------------------------
# Utility — prompt helpers
# ---------------------------------------------------------------------------

def format_example(ex):
    """Format a real example dict as readable text for inclusion in a prompt."""
    return (
        f"  Header : {ex['header']}\n"
        f"  Sender : {ex['sender']}\n"
        f"  URL    : {ex['url']}\n"
        f"  Body   :\n{ex['body']}"
    )

# ---------------------------------------------------------------------------
# Utility — API call with retry logic
# ---------------------------------------------------------------------------

def call_api(prompt):
    """
    Call the OpenAI API and return the response text.

    Retry behaviour:
    - RateLimitError  → wait 20 s, retry indefinitely
    - APIError        → wait 3 s, retry up to 3 times then raise
    - Always throttle 0.6 s before each attempt
    """
    api_error_attempts = 0

    while True:
        time.sleep(0.6)
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                max_tokens=4096,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.choices[0].message.content

        except openai.RateLimitError as exc:
            if "insufficient_quota" in str(exc):
                raise RuntimeError(
                    "OpenAI quota exhausted — add credits at platform.openai.com before continuing."
                ) from exc
            print("  [rate limit] waiting 20 s before retry…")
            time.sleep(20)

        except openai.APIError as exc:
            api_error_attempts += 1
            if api_error_attempts > 3:
                raise
            print(f"  [API error] {exc} — waiting 3 s (attempt {api_error_attempts}/3)…")
            time.sleep(3)

# ---------------------------------------------------------------------------
# Utility — JSON parsing
# ---------------------------------------------------------------------------

def parse_json_response(text):
    """
    Extract a JSON array from the model response.
    Strips markdown code fences and finds the outermost [ … ] block.
    Raises ValueError if no array is found or JSON is invalid.
    """
    text = re.sub(r"```(?:json)?", "", text).strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array found in model response")
    return json.loads(text[start : end + 1])

# ---------------------------------------------------------------------------
# Utility — heuristic filter
# ---------------------------------------------------------------------------

def heuristic_filter(emails):
    """
    Remove obviously malformed emails before self-reflection.
    Drops emails that:
    - have a body shorter than 40 characters
    - are missing a subject / header
    - have a sender without an @ sign
    """
    kept = []
    for email in emails:
        if len(email.get("body", "")) < 40:
            continue
        if not email.get("header", "").strip():
            continue
        if "@" not in email.get("sender", ""):
            continue
        kept.append(email)
    return kept

# ---------------------------------------------------------------------------
# Utility — self-reflection filter (DATAGEN Step 3)
# ---------------------------------------------------------------------------

def self_reflection_filter(emails, scenario_desc, label):
    """
    Ask the model to rate each email on realism and scenario fit (1–5).
    Discard emails whose average score is below 3.
    Falls back to keeping all emails if the reflection call fails.
    """
    if not emails:
        return emails

    emails_payload = json.dumps(
        [{"index": i, "header": e.get("header", ""), "body": e.get("body", "")}
         for i, e in enumerate(emails)],
        indent=2,
    )

    prompt = f"""You are a quality evaluator for a synthetic email generation pipeline.

The emails below were generated to be {label} emails matching this scenario:
{scenario_desc}

Rate each email on two criteria using a 1–5 integer scale:
- realism     : How realistic and authentic does this email appear as a genuine email?
- scenario_fit: How well does the email match the scenario description above?

Return ONLY a raw JSON array — no markdown, no explanation:
[
  {{"index": 0, "realism": 4, "scenario_fit": 3}},
  ...
]

Emails to evaluate:
{emails_payload}"""

    try:
        response_text = call_api(prompt)
        ratings = parse_json_response(response_text)
        score_map = {
            r["index"]: (r.get("realism", 0) + r.get("scenario_fit", 0)) / 2
            for r in ratings
            if "index" in r
        }
        kept = [e for i, e in enumerate(emails) if score_map.get(i, 0) >= 3]
        dropped = len(emails) - len(kept)
        if dropped:
            print(f"  [self-reflection] dropped {dropped} email(s) below score threshold")
        return kept
    except Exception as exc:
        print(f"  [self-reflection] failed ({exc}) — keeping all emails")
        return emails

# ---------------------------------------------------------------------------
# Utility — batch generation with parse-failure retry
# ---------------------------------------------------------------------------

def generate_batch(prompt, max_retries=3):
    """
    Call the API, parse the JSON response, and return the list of emails.
    Retries up to max_retries times on parse failure with exponential backoff.
    Returns an empty list if all retries are exhausted.
    """
    for attempt in range(max_retries):
        try:
            text = call_api(prompt)
            return parse_json_response(text)
        except (ValueError, json.JSONDecodeError) as exc:
            if attempt < max_retries - 1:
                wait = 2 ** attempt
                print(f"  [parse error] {exc} — retrying in {wait} s (attempt {attempt + 1}/{max_retries})…")
                time.sleep(wait)
            else:
                print(f"  [parse error] failed after {max_retries} attempts — skipping batch")
                return []
