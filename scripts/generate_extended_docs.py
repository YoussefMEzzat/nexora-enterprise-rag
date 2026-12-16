"""Generate the extended Nexora corpus (data/raw_extended): 20 more documents, 200+ chunks in total.

Why: on the 6-document corpus (17 chunks) "retrieve 20 -> rerank to 5" lets the reranker see
every chunk, so its 100% hit@5 says little about a real knowledge base. This corpus adds:

  * distractors - superseded / draft versions of the real policies with *different* numbers
    (HR 2024, travel 2025, travel draft 2027, incentives 2024, salary bands 2025), clearly
    marked, so the current policy stays the single correct answer;
  * near-duplicates - four product sheets with identical structure and different numbers,
    meeting notes that discuss (and reject) policy changes in the same vocabulary;
  * volume - procurement, legal, customer-support SOPs (EN + AR), engineering handbook.

Rules that keep the original 50 eval questions valid (enforced by tests/test_eval_set.py):
  * no new document states a *current* fact that an existing question asks about;
  * nothing answers the 8 unanswerable questions (no CEO, marriage / bereavement leave,
    company car, transport allowance, L5 band, headcount, device limits).

Usage:
    python scripts/generate_extended_docs.py
    python scripts/ingest.py --reset --collection nexora_docs_large --dir data/raw data/raw_extended
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_company_docs import write_docx, write_pdf  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw_extended"
EVERYONE = ["employee", "manager", "hr", "finance", "admin"]

# ============================================================== distractors (superseded / draft)

HR_2024 = {
    "title": "Nexora Tech - Human Resources Policy (v2.1, 2024) - SUPERSEDED",
    "sections": [
        ("Status of this document", [
            "SUPERSEDED: this version was replaced by the Human Resources Policy v3.2 on 1 January 2026. "
            "It is kept in the archive for reference only and must not be used to answer questions about "
            "current entitlements.",
        ]),
        ("1. Working Hours", [
            "In 2024, standard working hours were Sunday to Thursday, 8:30 AM to 4:30 PM (Cairo time), with a "
            "45-minute lunch break. There were no core collaboration hours and no flexible start.",
        ]),
        ("2. Remote Work", [
            "Employees who had completed their probation period could work remotely 1 day per week, subject to "
            "the line manager's approval every week. Fully remote arrangements were not permitted.",
        ]),
        "PAGE_BREAK",
        ("3. Annual Leave", [
            "Employees with less than 5 years of total experience were entitled to 18 working days of paid "
            "annual leave per year. Employees with 5 years or more of total experience were entitled to 25 "
            "working days.",
            "Up to 5 unused days could be carried over to the next year; carried-over days expired on June 30. "
            "Leave requests of 2 days or more had to be sent by email to HR at least 7 days in advance.",
        ]),
        ("4. Sick Leave", [
            "A medical certificate was required for any sick leave of 1 day or more. Employees received full pay "
            "for the first 15 days of sick leave per year and 50% of pay for the following 30 days.",
        ]),
        "PAGE_BREAK",
        ("5. Parental Leave", [
            "Female employees were entitled to 3 months of paid maternity leave. Male employees were entitled to "
            "3 working days of paternity leave.",
        ]),
        ("6. Probation", [
            "New hires had a probation period of 6 months, with 3 days notice on either side during probation. "
            "After probation the notice period was 1 month for all employees.",
        ]),
    ],
}

TRAVEL_2025 = {
    "title": "Nexora Tech - Travel and Expense Policy (Finance, 2025) - SUPERSEDED",
    "sections": [
        ("Status of this document", [
            "SUPERSEDED: replaced by the Travel and Expense Policy (Finance, 2026) on 1 January 2026. Archived "
            "copy; the allowances below no longer apply.",
        ]),
        ("1. Approval", [
            "In 2025 business travel had to be approved by the department head. International trips also needed "
            "the approval of the Chief Financial Officer.",
        ]),
        ("2. Daily Allowances", [
            "Domestic travel within Egypt: a daily allowance of 1,000 EGP. International travel: a daily "
            "allowance of 75 USD, or 100 USD for travel to the Gulf countries and Europe.",
            "Hotel limits were 2,500 EGP per night domestically and 150 USD per night internationally.",
        ]),
        "PAGE_BREAK",
        ("3. Flights", [
            "Economy class applied to all employees on all flights; business class was not permitted.",
        ]),
        ("4. Expense Claims", [
            "Claims had to be submitted within 45 days with scanned receipts and were reimbursed within 10 "
            "working days by bank transfer.",
        ]),
    ],
}

TRAVEL_DRAFT_2027 = {
    "title": "DRAFT - Travel and Expense Policy 2027 (NOT APPROVED)",
    "sections": [
        ("Status of this document", [
            "DRAFT - NOT APPROVED. A Finance proposal for discussion in the 2027 budget cycle. Until it is "
            "approved, the Travel and Expense Policy (Finance, 2026) remains in force and this draft must not "
            "be used for any trip.",
        ]),
        ("1. Proposed Daily Allowances", [
            "Proposed: domestic travel within Egypt 2,000 EGP per day; international travel 110 USD per day, or "
            "150 USD per day for travel to the Gulf countries and Europe.",
            "Proposed hotel limits: 4,500 EGP per night domestically and 220 USD per night internationally.",
        ]),
        "PAGE_BREAK",
        ("2. Proposed Flight Rules", [
            "Proposed: business class for flights longer than 4 hours for senior managers and above, and premium "
            "economy for all employees on flights longer than 8 hours.",
        ]),
        ("3. Proposed Expense Process", [
            "Proposed: claims within 21 days through the new expense app, with per diems paid in advance for "
            "trips longer than 5 days.",
        ]),
    ],
}

SALARY_2025 = {
    "title": "Nexora Tech - Salary Bands 2025 (RESTRICTED - HR only) - SUPERSEDED",
    "sections": [
        ("Status of this document", [
            "SUPERSEDED by Salary Bands 2026. Archived for audit purposes only.",
        ]),
        ("1. Engineering Bands 2025 (monthly gross, EGP)", [
            "Junior AI Engineer (L1): 20,000 - 28,000 EGP. AI Engineer (L2): 32,000 - 48,000 EGP. "
            "Senior AI Engineer (L3): 60,000 - 85,000 EGP. Staff Engineer (L4): 95,000 - 130,000 EGP.",
        ]),
        ("2. Annual Review 2025", [
            "The 2025 merit budget was 12% of the engineering payroll. An employee rated 'Exceeds Expectations' "
            "received an increase between 15% and 20%.",
        ]),
    ],
}

INCENTIVES_2024_AR = {
    "title": "لائحة الحوافز والمكافآت 2024 (ملغاة)",
    "sections": [
        ("تنبيه", [
            "هذه النسخة ملغاة منذ 1 يناير 2026 وحلت محلها لائحة الحوافز والمكافآت الحالية، وهي محفوظة في الأرشيف فقط "
            "ولا يُعمل بها.",
        ]),
        ("أولاً: المكافأة السنوية", [
            "كانت المكافأة السنوية تُصرف في شهر يونيو، وقيمتها نصف راتب شهر للتقييم «يلبي التوقعات» وراتب شهر واحد "
            "للتقييم «يفوق التوقعات».",
        ]),
        ("ثانياً: حافز ترشيح الموظفين", [
            "كان حافز الترشيح 6,000 جنيه مصري للوظائف التقنية و3,000 جنيه مصري للوظائف غير التقنية، ويُصرف بعد مرور "
            "6 أشهر على تعيين المرشح.",
        ]),
        ("ثالثاً: بدل التعلم والتطوير", [
            "كان بدل التعلم السنوي 12,000 جنيه مصري للدورات فقط، ولا يشمل الشهادات المهنية أو المؤتمرات.",
        ]),
        ("رابعاً: بدل العمل الإضافي", [
            "كان العمل الإضافي يُحتسب بأجر الساعة مضروباً في 1.35 أيام العمل العادية، وفي 1.75 أيام الجمعة والعطلات الرسمية.",
        ]),
    ],
}

DUBAI_AR = {
    "title": "دليل الموظف الجديد - فرع دبي",
    "sections": [
        ("نبذة عن فرع دبي", [
            "افتُتح فرع دبي عام 2023 في مدينة دبي للإنترنت، ويخدم عملاء دول الخليج في المبيعات والتنفيذ والدعم الفني. "
            "يتبع الفرع إدارياً المقر الرئيسي في الشيخ زايد، ويطبق نفس سياسات الشركة إلا ما تنص عليه قوانين دولة الإمارات.",
        ]),
        ("الإقامة وتصريح العمل", [
            "تتولى إدارة الموارد البشرية في فرع دبي استخراج تصريح العمل والإقامة للموظف الجديد، وتستغرق الإجراءات عادةً "
            "من 10 إلى 15 يوم عمل بعد وصول الموظف. يشمل ذلك الفحص الطبي وبصمة الهوية الإماراتية.",
            "لا يجوز للموظف بدء العمل الفعلي مع العملاء قبل صدور تصريح العمل.",
        ]),
        ("السكن والانتقال", [
            "تتحمل الشركة تكلفة إقامة فندقية لمدة 30 يوماً للموظف المنتقل من مصر إلى دبي، ويُحدد بدل السكن الشهري بعد ذلك "
            "في عقد العمل حسب الدرجة الوظيفية.",
        ]),
        ("الاجتماعات الأسبوعية", [
            "يُعقد اجتماع أسبوعي لفريق فرع دبي كل يوم اثنين الساعة 10 صباحاً بتوقيت الإمارات لمراجعة صفقات العملاء "
            "ومشروعات التنفيذ. يُنشر جدول الأعمال على قناة الفرع في Slack قبل الاجتماع بيوم.",
        ]),
        ("العطلات الرسمية في دبي", [
            "يتبع فرع دبي العطلات الرسمية المعتمدة في دولة الإمارات وليس العطلات المصرية، وتُنشر قائمة العطلات السنوية "
            "في شهر ديسمبر من كل عام.",
        ]),
    ],
}

# ============================================================== procurement, legal, engineering

PROCUREMENT_EN = {
    "title": "Nexora Tech - Procurement Policy (v1.4, 2026)",
    "sections": [
        ("1. Purpose and Scope", [
            "This policy governs every purchase of goods, software and services made on behalf of Nexora Tech, "
            "in Egypt and in the Dubai branch. Its goals are value for money, transparent vendor selection and "
            "a complete audit trail. Purchases paid personally and claimed as expenses are covered by the Travel "
            "and Expense Policy instead.",
            "All purchase requests are raised in the vendor portal. A purchase order must exist before any "
            "invoice can be paid; invoices without a matching purchase order are returned to the vendor.",
        ]),
        "PAGE_BREAK",
        ("2. Approval Thresholds", [
            "Purchases up to 20,000 EGP may be approved by the requester's line manager. Purchases from 20,001 "
            "EGP to 250,000 EGP require approval from the Finance Director. Purchases above 250,000 EGP require "
            "approval from the Chief Financial Officer and a written business case.",
            "Splitting a purchase into smaller orders to stay below a threshold is a policy violation and is "
            "reported to Internal Audit.",
        ]),
        "PAGE_BREAK",
        ("3. Quotations", [
            "Purchases above 50,000 EGP require at least three written quotations from independent vendors. The "
            "comparison sheet, including price, delivery time and support terms, is attached to the request. A "
            "single-source purchase needs a written justification signed by the Finance Director.",
        ]),
        "PAGE_BREAK",
        ("4. Vendor Onboarding", [
            "New vendors submit their commercial register, tax card and bank letter through the vendor portal. "
            "Finance verifies the documents within 5 working days. Vendors that will process company or customer "
            "data must also pass an information security review before the first purchase order.",
        ]),
        "PAGE_BREAK",
        ("5. Software and Cloud Purchases", [
            "Software subscriptions, SaaS tools and cloud services always need a review by the IT Security team, "
            "whatever the amount. Free trials that require company data are treated as purchases. Annual "
            "subscriptions are preferred over monthly billing when the saving is above 10%.",
        ]),
        "PAGE_BREAK",
        ("6. Payment Terms", [
            "Standard payment terms are 45 days from the date a correct invoice is received. Advance payments "
            "above 30% of the order value need Finance Director approval. Payments to vendors are made only by "
            "bank transfer, never in cash.",
        ]),
        "PAGE_BREAK",
        ("7. Conflicts of Interest", [
            "Employees must declare any family or financial relationship with a vendor before taking part in a "
            "selection. Gifts from vendors above 1,000 EGP in value must be declined or reported to Compliance "
            "within 5 working days.",
        ]),
        "PAGE_BREAK",
        ("8. Receiving and Asset Tagging", [
            "Goods are received by the requester, who confirms delivery in the vendor portal within 3 working "
            "days. Hardware above 10,000 EGP is tagged by IT as a company asset and added to the asset register "
            "before it is handed to the employee.",
        ]),
    ],
}

PROCUREMENT_AR = {
    "title": "إجراءات المشتريات - دليل عملي",
    "sections": [
        ("أولاً: إنشاء طلب الشراء", [
            "يُنشئ الموظف طلب الشراء على بوابة الموردين مع وصف واضح للمنتج أو الخدمة والكمية والميزانية المتوقعة. "
            "يجب إرفاق عروض الأسعار وأي مواصفات فنية قبل إرسال الطلب للاعتماد.",
        ]),
        ("ثانياً: مسار الاعتماد", [
            "يمر الطلب على المدير المباشر أولاً ثم على الإدارة المالية حسب قيمة الشراء الموضحة في سياسة المشتريات. "
            "لا يجوز التعاقد شفهياً مع أي مورد قبل اعتماد أمر الشراء على البوابة.",
        ]),
        ("ثالثاً: تسجيل مورد جديد", [
            "يقدم المورد الجديد السجل التجاري والبطاقة الضريبية وخطاب البنك من خلال البوابة، وتراجع الإدارة المالية "
            "المستندات خلال 5 أيام عمل. الموردون الذين سيتعاملون مع بيانات العملاء يخضعون لمراجعة أمن المعلومات أولاً.",
        ]),
        ("رابعاً: الاستلام", [
            "يؤكد الموظف استلام البضاعة أو الخدمة على البوابة خلال 3 أيام عمل من التسليم، ولا تُصرف الفاتورة قبل "
            "تأكيد الاستلام. الأجهزة التي تزيد قيمتها على 10,000 جنيه تُسجل كأصول للشركة قبل تسليمها للموظف.",
        ]),
        ("خامساً: الدفع للموردين", [
            "تُسدد الفواتير خلال 45 يوماً من استلام فاتورة صحيحة، ويتم الدفع بالتحويل البنكي فقط. الدفعات المقدمة "
            "التي تزيد على 30% من قيمة الطلب تحتاج إلى موافقة المدير المالي.",
        ]),
        ("سادساً: الهدايا وتعارض المصالح", [
            "يجب على الموظف الإفصاح عن أي علاقة عائلية أو مالية بالمورد قبل المشاركة في الاختيار. الهدايا التي تزيد "
            "قيمتها على 1,000 جنيه تُرفض أو يُبلغ عنها قسم الالتزام خلال 5 أيام عمل.",
        ]),
    ],
}

LEGAL_EN = {
    "title": "Nexora Tech - Legal and Contracts Guide (2026)",
    "sections": [
        ("1. Who May Sign Contracts", [
            "Only authorised signatories may sign contracts on behalf of Nexora Tech. Customer contracts up to "
            "500,000 EGP in annual value may be signed by the Head of Sales; larger customer contracts and all "
            "partnership agreements are signed by the Managing Director. Employees must never sign a vendor's "
            "standard terms online without Legal review.",
        ]),
        "PAGE_BREAK",
        ("2. Non-Disclosure Agreements", [
            "A mutual NDA based on the Legal template is required before any confidential discussion with a "
            "prospect or partner. Standard NDAs run for 3 years from signature. Changes to the template's "
            "governing law or liability clauses need Legal approval and usually take 2 working days.",
        ]),
        "PAGE_BREAK",
        ("3. Data Processing Agreements", [
            "Every customer whose personal data we process signs a Data Processing Agreement. Customer data is "
            "hosted in the region agreed in the DPA, and sub-processors are listed in its annex. Customers are "
            "notified of a new sub-processor 30 days before it starts processing their data.",
        ]),
        "PAGE_BREAK",
        ("4. Record Retention", [
            "Signed contracts are kept for 10 years after expiry. Financial records and invoices are kept for 5 "
            "years as required by Egyptian tax law. Recruitment files of rejected candidates are deleted after 1 "
            "year unless the candidate agreed to a longer period.",
        ]),
        "PAGE_BREAK",
        ("5. Intellectual Property", [
            "Everything employees create in the course of their work, including code, models, datasets and "
            "documentation, belongs to Nexora Tech. Side projects that use company equipment, data or working "
            "hours need written approval from the Head of Engineering before any publication.",
        ]),
        "PAGE_BREAK",
        ("6. Open-Source Software", [
            "Libraries under permissive licences (MIT, BSD, Apache 2.0) may be used in products without "
            "approval. Libraries under the GPL or AGPL must not be included in software delivered to customers "
            "without written approval from Legal. Contributions to external open-source projects need approval "
            "from the Head of Engineering.",
        ]),
        "PAGE_BREAK",
        ("7. Disputes and Claims", [
            "Any letter from a lawyer, a court or a regulator must be forwarded to legal@nexora.example on the "
            "day it is received. Employees must not reply to such letters themselves or discuss them with the "
            "other party.",
        ]),
        "PAGE_BREAK",
        ("8. Trademarks and Brand", [
            "The names Nexora, Nexora Assist, Nexora Vision, Nexora DocsAI and Nexora Voice are registered "
            "trademarks in Egypt and the UAE. Customer logos may appear in marketing material only with the "
            "customer's written consent, which Sales keeps on file.",
        ]),
    ],
}

ENGINEERING_EN = {
    "title": "Nexora Tech - Engineering Handbook (2026)",
    "sections": [
        ("1. Code Review", [
            "Every change to a production repository needs one approving review from an engineer who did not "
            "write it; changes to authentication, billing or data deletion need two. Reviews should be completed "
            "within 1 working day. Authors keep pull requests under 400 changed lines where possible.",
        ]),
        "PAGE_BREAK",
        ("2. Branching and Releases", [
            "Teams work on short-lived branches merged into main. Production releases happen on Monday to "
            "Wednesday; releases on Thursday need the approval of the Head of Engineering, because fewer "
            "engineers are available during the weekend. Every release has a written rollback plan.",
        ]),
        "PAGE_BREAK",
        ("3. On-Call Rotation", [
            "Each product team runs a weekly on-call rotation from Sunday 9:00 AM to the following Sunday. The "
            "on-call engineer acknowledges a production page within 5 minutes and receives an on-call allowance "
            "set by HR. Engineers in their first 3 months are shadows, not primary on-call.",
        ]),
        "PAGE_BREAK",
        ("4. Production Incident Severity", [
            "SEV1: a product is down or customer data is at risk; an incident commander is appointed within 15 "
            "minutes and customers are informed within 1 hour. SEV2: a major feature is degraded. SEV3: a minor "
            "bug with a workaround. Every SEV1 and SEV2 gets a written post-mortem within 5 working days.",
        ]),
        "PAGE_BREAK",
        ("5. Model Evaluation Before Release", [
            "No model reaches production without an offline evaluation on a frozen test set and a comparison "
            "with the current production model. Arabic and English results are reported separately, and a "
            "regression of more than 2 points on any language blocks the release.",
        ]),
        "PAGE_BREAK",
        ("6. GPU and Cloud Usage", [
            "GPU instances are requested through the platform team and tagged with a project code. Idle GPU "
            "instances are stopped automatically after 2 hours without activity. Monthly cloud spending per team "
            "is reviewed in the first week of the following month.",
        ]),
        "PAGE_BREAK",
        ("7. Documentation", [
            "Every service has a README with its owner, run-book and dashboards. Architecture decisions are "
            "recorded as short decision records in the repository, including the alternatives that were "
            "rejected and why.",
        ]),
        "PAGE_BREAK",
        ("8. Technical Debt", [
            "Teams reserve 20% of each sprint for technical debt, tests and tooling. Debt items are tracked in "
            "the backlog with an estimate of the risk they carry, and the Head of Engineering reviews the debt "
            "list every quarter.",
        ]),
    ],
}

# ============================================================== customer support SOPs

SUPPORT_EN = {
    "title": "Nexora Tech - Customer Support Standard Operating Procedures (v3, 2026)",
    "sections": [
        ("1. Channels and Hours", [
            "Customers reach support through the customer portal, email and, for Enterprise plans, a dedicated "
            "WhatsApp Business line. Standard support hours are Sunday to Thursday, 8:00 AM to 8:00 PM Cairo "
            "time. Enterprise customers have 24/7 coverage for P1 tickets.",
        ]),
        "PAGE_BREAK",
        ("2. Ticket Priorities", [
            "P1: the customer's production use of a Nexora product is down. P2: a major feature is impaired "
            "without a workaround. P3: a feature is impaired but a workaround exists. P4: questions, how-to "
            "requests and feature requests. The support engineer may change the priority the customer selected, "
            "with a note explaining why.",
        ]),
        "PAGE_BREAK",
        ("3. Response Targets", [
            "First-response targets: P1 within 15 minutes, P2 within 2 hours, P3 within 1 business day and P4 "
            "within 2 business days. A first response means a human reply that confirms the impact, not an "
            "automatic acknowledgement.",
        ]),
        "PAGE_BREAK",
        ("4. Escalation", [
            "A P1 ticket is escalated to the on-call engineer immediately and to the Head of Customer Support if "
            "it is not resolved within 2 hours. P2 tickets are escalated to engineering after 1 business day "
            "without progress. Customers are updated every 30 minutes during a P1.",
        ]),
        "PAGE_BREAK",
        ("5. Service Credits", [
            "When a product misses its monthly uptime commitment, the customer may claim a service credit within "
            "30 days of the end of the month. Credits are calculated from the product's SLA and applied to the "
            "next invoice; they are never paid in cash.",
        ]),
        "PAGE_BREAK",
        ("6. Refunds", [
            "Refunds for annual subscriptions are possible within 14 days of the start of the subscription. After "
            "14 days, the customer may cancel renewal but receives no refund for the current term. Refunds above "
            "5,000 USD need approval from the Finance Director.",
        ]),
        "PAGE_BREAK",
        ("7. Tone and Language", [
            "Support engineers answer in the customer's language: Arabic, English or French. Replies avoid "
            "internal jargon, state the next step and its time, and never blame the customer. Templates exist "
            "for common answers but must be personalised.",
        ]),
        "PAGE_BREAK",
        ("8. Customer Data in Tickets", [
            "Support engineers must not ask customers to send passwords, API keys or full identity documents in a "
            "ticket. Screenshots that contain personal data are deleted from the ticket after it is closed. Data "
            "needed for debugging is moved to the secure debugging workspace.",
        ]),
        "PAGE_BREAK",
        ("9. Closing Tickets", [
            "A ticket is closed when the customer confirms the solution or after 5 business days without a "
            "reply to a proposed solution. Every closed ticket triggers a one-question satisfaction survey.",
        ]),
        "PAGE_BREAK",
        ("10. Quality Reviews", [
            "Team leads review 5 random closed tickets per engineer each month against the quality checklist: "
            "correct priority, response time, accuracy, tone and documentation. Results are discussed in monthly "
            "one-to-one meetings.",
        ]),
    ],
}

SUPPORT_AR = {
    "title": "إجراءات دعم العملاء - النسخة العربية",
    "sections": [
        ("أولاً: قنوات الدعم", [
            "يتواصل العملاء مع الدعم الفني من خلال بوابة العملاء والبريد الإلكتروني، ولعملاء الباقة المؤسسية خط واتساب "
            "مخصص. مواعيد الدعم من الأحد إلى الخميس من 8 صباحاً حتى 8 مساءً بتوقيت القاهرة.",
        ]),
        ("ثانياً: أولويات التذاكر", [
            "P1: توقف استخدام العميل لأحد منتجات نكسورا في بيئة الإنتاج. P2: تعطل ميزة رئيسية دون حل بديل. P3: تعطل "
            "ميزة مع وجود حل بديل. P4: الاستفسارات وطلبات الميزات الجديدة.",
        ]),
        ("ثالثاً: أوقات الرد", [
            "يجب أن يكون أول رد على تذاكر P1 خلال 15 دقيقة، وعلى تذاكر P2 خلال ساعتين، وعلى تذاكر P3 خلال يوم عمل "
            "واحد، وعلى تذاكر P4 خلال يومي عمل. الرد الآلي لا يُحتسب رداً أول.",
        ]),
        ("رابعاً: التصعيد", [
            "تُصعد تذكرة P1 فوراً إلى مهندس المناوبة، وإلى رئيس قسم دعم العملاء إذا لم تُحل خلال ساعتين، ويتم تحديث "
            "العميل كل 30 دقيقة أثناء المشكلة.",
        ]),
        ("خامساً: استرداد المبالغ", [
            "يمكن استرداد قيمة الاشتراك السنوي خلال 14 يوماً من بدايته فقط، وبعدها يمكن للعميل إلغاء التجديد دون "
            "استرداد. المبالغ التي تزيد على 5,000 دولار تحتاج إلى موافقة المدير المالي.",
        ]),
        ("سادساً: أسلوب التواصل", [
            "يرد مهندس الدعم بلغة العميل، ويتجنب المصطلحات الداخلية، ويوضح الخطوة التالية وموعدها، ولا يلوم العميل "
            "أبداً. يمكن استخدام القوالب الجاهزة مع تخصيصها لكل عميل.",
        ]),
        ("سابعاً: بيانات العملاء في التذاكر", [
            "لا يجوز أن يطلب مهندس الدعم من العميل إرسال كلمات المرور أو مفاتيح الـ API أو صور كاملة لإثبات الهوية "
            "داخل التذكرة، وتُحذف الصور التي تحتوي على بيانات شخصية بعد إغلاق التذكرة.",
        ]),
        ("ثامناً: إغلاق التذاكر", [
            "تُغلق التذكرة عندما يؤكد العميل الحل أو بعد 5 أيام عمل دون رد على الحل المقترح، ويُرسل للعميل استبيان "
            "رضا من سؤال واحد بعد الإغلاق.",
        ]),
    ],
}

# ============================================================== product sheets (near-duplicates)

PRODUCTS = [
    {
        "file": "product_nexora_assist_en.pdf", "name": "Nexora Assist",
        "what": "an Arabic-first conversational assistant for customer-service teams in banks, telecoms and retail",
        "detail": "It understands Modern Standard Arabic, Egyptian and Gulf dialects, and hands a conversation to a "
                  "human agent when its confidence drops below a configurable threshold.",
        "deploy": "Nexora-hosted cloud in the EU (Frankfurt) region, or on-premises on the customer's Kubernetes "
                  "cluster for Enterprise plans",
        "rpm_starter": 120, "rpm_business": 600, "burst": 20,
        "plans": [("Starter", "1,500 USD per month", "up to 3 agent seats"),
                  ("Business", "6,000 USD per month", "up to 25 agent seats"),
                  ("Enterprise", "custom pricing", "unlimited agent seats and on-premises deployment")],
        "sla": "99.9%", "credit": "10%", "retention": 30,
        "langs": "Arabic (MSA, Egyptian, Gulf), English and French",
        "formats": "website chat widget, WhatsApp Business, Microsoft Teams and the REST API",
        "releases": [("4.2", "March 2026", "a Gulf-dialect intent model that reduced escalations to human agents"),
                     ("4.1", "November 2025", "WhatsApp message templates and broadcast campaigns"),
                     ("4.0", "June 2025", "a new analytics dashboard with containment and CSAT trends")],
    },
    {
        "file": "product_nexora_vision_en.pdf", "name": "Nexora Vision",
        "what": "a document-understanding service that extracts data from Arabic and English IDs, invoices and forms",
        "detail": "It returns structured JSON with a confidence score per field, and flags documents that look "
                  "edited or photographed from a screen.",
        "deploy": "Nexora-hosted cloud in the UAE (Dubai) region, or as an on-premises container for customers "
                  "that cannot send documents outside their network",
        "rpm_starter": 60, "rpm_business": 300, "burst": 10,
        "plans": [("Starter", "900 USD per month", "up to 5,000 documents per month"),
                  ("Business", "4,500 USD per month", "up to 50,000 documents per month"),
                  ("Enterprise", "custom pricing", "unlimited documents and on-premises deployment")],
        "sla": "99.5%", "credit": "5%", "retention": 7,
        "langs": "Arabic and English documents, including handwritten Arabic digits",
        "formats": "JPEG, PNG, PDF and TIFF up to 20 MB per file",
        "releases": [("3.0", "February 2026", "Egyptian national ID back-side extraction and tamper detection"),
                     ("2.6", "September 2025", "multi-page invoice support"),
                     ("2.5", "April 2025", "a batch API for up to 500 documents per request")],
    },
    {
        "file": "product_nexora_docsai_en.pdf", "name": "Nexora DocsAI",
        "what": "an enterprise search and question-answering product over a company's own documents",
        "detail": "It answers with citations to the source page and refuses to answer when the documents do not "
                  "contain the information.",
        "deploy": "Nexora-hosted cloud in the EU (Frankfurt) region, or a private deployment in the customer's "
                  "own cloud account",
        "rpm_starter": 100, "rpm_business": 400, "burst": 15,
        "plans": [("Starter", "1,200 USD per month", "up to 10,000 indexed pages"),
                  ("Business", "5,000 USD per month", "up to 200,000 indexed pages"),
                  ("Enterprise", "custom pricing", "unlimited pages, single sign-on and private deployment")],
        "sla": "99.9%", "credit": "10%", "retention": 90,
        "langs": "Arabic and English, including cross-lingual search between them",
        "formats": "PDF, DOCX, PPTX, HTML and plain text, with connectors for SharePoint and Google Drive",
        "releases": [("2.3", "April 2026", "permission-aware retrieval that respects document access rights"),
                     ("2.2", "December 2025", "hybrid keyword and semantic search"),
                     ("2.0", "July 2025", "answers with page-level citations")],
    },
    {
        "file": "product_nexora_voice_en.pdf", "name": "Nexora Voice",
        "what": "Arabic speech-to-text and call analytics for contact centres",
        "detail": "It transcribes calls in real time, separates agent and customer speakers, and highlights "
                  "complaints, cancellation intent and compliance phrases.",
        "deploy": "Nexora-hosted cloud in the UAE (Dubai) region; on-premises deployment is planned but not yet "
                  "available",
        "rpm_starter": 30, "rpm_business": 200, "burst": 5,
        "plans": [("Starter", "1,000 USD per month", "up to 2,000 call minutes per month"),
                  ("Business", "4,000 USD per month", "up to 20,000 call minutes per month"),
                  ("Enterprise", "custom pricing", "unlimited call minutes and custom vocabulary")],
        "sla": "99.5%", "credit": "5%", "retention": 14,
        "langs": "Egyptian, Gulf and Levantine Arabic, plus English",
        "formats": "live SIP streams, WAV and MP3 recordings up to 2 hours",
        "releases": [("1.2", "May 2026", "real-time sentiment for supervisors"),
                     ("1.1", "January 2026", "speaker separation for two-party calls"),
                     ("1.0", "October 2025", "general availability after a beta with three call-centre customers")],
    },
]


def product_doc(p: dict) -> dict:
    n = p["name"]
    plans = " ".join(f"The {name} plan costs {price} and includes {incl}." for name, price, incl in p["plans"])
    releases = " ".join(f"Version {v} ({when}) introduced {what}." for v, when, what in p["releases"])
    return {
        "title": f"{n} - Product Sheet (2026)",
        "sections": [
            (f"1. {n} Overview", [
                f"{n} is {p['what']}. {p['detail']}",
                f"{n} is sold as a subscription with three plans and is supported by the Nexora Customer Support "
                f"team under the Customer Support SOPs.",
            ]),
            "PAGE_BREAK",
            ("2. Deployment Options", [
                f"{n} is available as {p['deploy']}. Customers choose the region at onboarding; moving an existing "
                f"tenant to another region is a paid professional-services project.",
            ]),
            "PAGE_BREAK",
            ("3. API Access and Rate Limits", [
                f"The {n} REST API allows {p['rpm_starter']} requests per minute per API key on the Starter plan and "
                f"{p['rpm_business']} requests per minute on the Business plan, with bursts of up to {p['burst']} "
                f"requests per second. Enterprise limits are agreed in the contract.",
                "Requests above the limit receive HTTP 429 with a Retry-After header; clients should retry with "
                "exponential backoff. API keys are created in the customer portal and can be rotated at any time.",
            ]),
            "PAGE_BREAK",
            ("4. Pricing Plans", [plans, "Prices exclude VAT. Annual billing gives a 15% discount."]),
            "PAGE_BREAK",
            ("5. Service Level Agreement", [
                f"{n} has a monthly uptime commitment of {p['sla']}. If uptime falls below the commitment, the "
                f"customer receives a service credit of {p['credit']} of the monthly fee, claimed as described in "
                f"the Customer Support SOPs.",
            ]),
            "PAGE_BREAK",
            ("6. Data Retention and Privacy", [
                f"{n} keeps customer inputs for {p['retention']} days for debugging and then deletes them. Inputs are "
                f"never used to train shared models unless the customer opts in in writing.",
            ]),
            "PAGE_BREAK",
            ("7. Languages and Formats", [
                f"Supported languages: {p['langs']}. Supported inputs and channels: {p['formats']}.",
            ]),
            "PAGE_BREAK",
            ("8. Release Notes", [releases]),
        ],
    }


# ============================================================== meeting notes (EN, 27 weekly pages)

# Each topic is discussed three times as the weeks go on (raised -> discussed -> closed). Several
# use the vocabulary of current policies, without ever changing them.
MEETING_TOPICS = [
    ("Remote work request", [
        "HR raised a request from the engineering team to allow 3 remote days per week instead of the current "
        "arrangement. HR will collect office attendance data before the topic is discussed again.",
        "HR presented attendance data: average office presence is 3.4 days per week, lower in teams with "
        "customers abroad. Team leads were split, and Finance raised the cost of half-empty floors.",
        "Decision: the proposal to allow 3 remote days per week was rejected. There is no change to the HR "
        "policy; the topic may be revisited at the end of the year.",
    ]),
    ("2027 travel draft", [
        "Finance shared a first draft of the 2027 Travel and Expense Policy with higher daily allowances. The draft "
        "is not approved and must not be used for current trips.",
        "Department heads commented on the 2027 travel draft. Sales asked for a higher Gulf allowance because of "
        "hotel prices in Riyadh; Engineering asked for premium economy on long flights.",
        "The 2027 travel draft was postponed to the 2027 budget cycle. The 2026 Travel and Expense Policy remains "
        "in force without changes.",
    ]),
    ("Office move", [
        "Facilities presented the fit-out plan for the new floor in the Sheikh Zayed building: 140 desks, 12 "
        "meeting rooms and a recording studio for product demos.",
        "The office move is planned for the weekend of 14 May 2026. Every team lead must send a seating plan by "
        "30 April; IT will move laptops and docking stations on the Saturday.",
        "The office move was completed. Open issues: two meeting rooms without screens and slow lift access in the "
        "morning; Facilities will report back in two weeks.",
    ]),
    ("Engineering hiring", [
        "Engineering requested 12 new positions for the second quarter, mainly for Nexora Voice and Nexora DocsAI. "
        "HR asked for prioritisation because interview capacity is limited.",
        "Hiring status: 5 offers accepted, 3 in negotiation. Interview panels will be reduced from four to three "
        "interviews to shorten time to offer.",
        "Engineering hiring for the quarter is closed with 10 of 12 positions filled; the remaining 2 move to the "
        "next quarter's plan.",
    ]),
    ("Support backlog", [
        "Customer Support reported a backlog of 340 open tickets after the Nexora Vision 3.0 release. Most are P3 "
        "and P4 questions about the new ID extraction fields.",
        "The support backlog fell to 190 tickets after a new help-centre article and two weekend shifts. P1 "
        "first-response performance stayed within target.",
        "The support backlog is back to normal at 85 open tickets. The weekend shifts end this week.",
    ]),
    ("Phishing simulation", [
        "IT Security shared results of the quarterly phishing simulation: 7% of employees clicked the link and 2% "
        "entered credentials on the fake page.",
        "IT Security will run a mandatory 30-minute refresher for everyone who entered credentials in the "
        "phishing simulation, plus short reminders in the all-company Slack channel.",
        "The refresher training is complete. The next phishing simulation will run without notice in the next "
        "quarter.",
    ]),
    ("Dubai branch", [
        "The Dubai branch reported delays in work permits for two new hires; both are waiting for the medical test "
        "appointment.",
        "Dubai branch update: both work permits were issued. The branch needs four more desks and will rent extra "
        "space in the same Dubai Internet City building.",
        "Dubai branch: the extra office space is ready and the branch held its first customer workshop there.",
    ]),
    ("Nexora Voice launch", [
        "Product proposed a general-availability date for Nexora Voice after the beta with three call-centre "
        "customers. Sales wants a launch event in Cairo.",
        "Nexora Voice launch preparation: pricing confirmed with three plans; marketing material is waiting for "
        "customer approval of logos.",
        "Nexora Voice is generally available. The first paying customers are two Egyptian banks and one Saudi "
        "telecom operator.",
    ]),
    ("Learning budget usage", [
        "HR reported that only 41% of the yearly learning allowance budget has been used so far. Many employees do "
        "not know how to request it.",
        "HR will publish a short how-to on requesting the learning allowance and a list of recommended courses and "
        "certifications per role.",
        "Learning budget usage rose to 63% after the how-to was published. AWS and Azure certifications are the "
        "most requested.",
    ]),
    ("Vendor portal", [
        "Finance announced the new vendor portal for purchase requests and vendor onboarding. Paper purchase forms "
        "will no longer be accepted after the go-live.",
        "Vendor portal training sessions were held for all managers. Finance asked teams to migrate open purchase "
        "requests before the go-live date.",
        "The vendor portal is live. Invoices without a matching purchase order in the portal are now returned to "
        "the vendor.",
    ]),
    ("Cloud GPU costs", [
        "The platform team reported cloud GPU spending 22% above budget, driven by experiments left running over "
        "weekends.",
        "Automatic shutdown of idle GPU instances after 2 hours is now enabled. The platform team is evaluating "
        "reserved instances for the training cluster.",
        "Cloud GPU spending is back within budget. Reserved instances were bought for the training cluster for one "
        "year.",
    ]),
    ("Ramadan schedule", [
        "HR proposed reduced working hours during Ramadan, from 10:00 AM to 3:00 PM, in line with common practice "
        "in Egypt.",
        "The Ramadan schedule was confirmed. Customer Support keeps its normal hours through shifts, and meetings "
        "should not be scheduled after 2:30 PM.",
        "Normal working hours resume after the Eid holiday. HR thanked the teams for covering support shifts.",
    ]),
    ("Company offsite", [
        "HR suggested a two-day company offsite in El Gouna in October, combining planning sessions and team "
        "activities.",
        "Offsite planning: the hotel is booked for 15 and 16 October; each department will run one planning "
        "session.",
        "The offsite agenda is final. Transport by bus leaves from the Sheikh Zayed office at 7:00 AM.",
    ]),
    ("Customer satisfaction", [
        "Customer Support shared the quarterly satisfaction score: 4.4 out of 5, with the lowest scores on response "
        "time for P3 tickets.",
        "Support will test a new triage step to route P3 tickets to product specialists. The goal is to reach a "
        "satisfaction score of 4.6.",
        "The triage step raised the P3 satisfaction score and will stay. The overall quarterly score is 4.5.",
    ]),
    ("Data retention review", [
        "Legal asked every team to list where customer data is stored, ahead of the yearly data retention review.",
        "Legal found test datasets with real customer documents in two engineering buckets; they must be deleted "
        "or anonymised.",
        "The data retention review is complete. All test datasets are now anonymised, and the review will repeat "
        "every year.",
    ]),
    ("Mid-year reviews", [
        "HR presented the calendar for mid-year performance reviews in July, including a calibration session per "
        "department.",
        "Managers must finish self-assessments and manager assessments by 20 July; calibration sessions run in the "
        "last week of July.",
        "Mid-year reviews are complete. HR will share anonymised rating distributions per department.",
    ]),
    ("Summer internships", [
        "HR proposed a summer internship programme for 20 students in AI engineering, support and marketing.",
        "Internship selection: 20 interns chosen from 640 applications; each intern gets a mentor from the hosting "
        "team.",
        "The internship programme ended with demo presentations. Four interns received offers for after "
        "graduation.",
    ]),
    ("Bank SLA incident", [
        "A banking customer of Nexora Assist reported an outage of 3 hours. Engineering classified it as SEV1 and "
        "a post-mortem is in progress.",
        "Post-mortem of the banking outage: an expired certificate on the on-premises cluster. Monitoring for "
        "certificate expiry is now in place.",
        "The bank received its SLA service credit on the next invoice and confirmed renewal of its contract.",
    ]),
]

MEETING_DATES = [
    "4 January 2026", "11 January 2026", "18 January 2026", "25 January 2026", "1 February 2026",
    "8 February 2026", "15 February 2026", "22 February 2026", "1 March 2026", "8 March 2026",
    "15 March 2026", "22 March 2026", "29 March 2026", "5 April 2026", "12 April 2026", "19 April 2026",
    "26 April 2026", "3 May 2026", "10 May 2026", "17 May 2026", "24 May 2026", "31 May 2026",
    "7 June 2026", "14 June 2026", "21 June 2026", "28 June 2026", "5 July 2026",
]


def meeting_notes() -> dict:
    # stage 1 of every topic, then stage 2, then stage 3: two items per weekly meeting
    items = [(topic, texts[stage]) for stage in range(3) for topic, texts in MEETING_TOPICS]
    sections: list = []
    for i, date in enumerate(MEETING_DATES):
        (t1, x1), (t2, x2) = items[2 * i], items[2 * i + 1]
        if i:
            sections.append("PAGE_BREAK")
        sections.append((f"Leadership weekly sync - {date}", [
            "Attendees: Managing Director, Head of Engineering, HR Director, Finance Director, Head of Sales, "
            "Head of Customer Support. Notes taken by the office of the Managing Director.",
            f"{t1}. {x1}",
            f"{t2}. {x2}",
            "These notes record discussions only. Company policies change only when a new policy version is "
            "published.",
        ]))
    return {"title": "Nexora Tech - Leadership Meeting Notes, January to July 2026", "sections": sections}


MEETING_TOPICS_AR = [
    ("نظام الحضور", [
        "عرضت الموارد البشرية مقترح تحديث نظام تسجيل الحضور ليعمل من تطبيق الموبايل بدلاً من أجهزة البصمة.",
        "تمت تجربة تطبيق الحضور مع فريق المبيعات لمدة أسبوعين، وظهرت مشكلات في تحديد الموقع داخل المبنى الجديد.",
        "تقرر تأجيل تطبيق الحضور الجديد حتى حل مشكلة تحديد الموقع، والاستمرار في أجهزة البصمة حالياً.",
    ]),
    ("استبيان رضا الموظفين", [
        "تم إطلاق استبيان رضا الموظفين السنوي، ويستمر لمدة أسبوعين مع ضمان سرية الإجابات.",
        "بلغت نسبة المشاركة في الاستبيان 78%، وأعلى المحاور رضا هي بيئة العمل وأقلها وضوح المسار الوظيفي.",
        "ستعمل الموارد البشرية مع المديرين على خطة لتوضيح المسار الوظيفي لكل درجة خلال الربع القادم.",
    ]),
    ("مقترح زيادة بدل التعلم", [
        "تقدم فريق الهندسة بمقترح لزيادة بدل التعلم السنوي إلى 30,000 جنيه بسبب ارتفاع أسعار الشهادات السحابية.",
        "ناقشت الإدارة المالية تكلفة مقترح زيادة بدل التعلم، وطلبت دراسة متوسط استخدام البدل أولاً.",
        "تقرر رفض مقترح زيادة بدل التعلم في الوقت الحالي، ولا تغيير في لائحة الحوافز والمكافآت.",
    ]),
    ("برنامج التدريب الصيفي", [
        "تم فتح باب التقديم لبرنامج التدريب الصيفي للطلاب في تخصصات الذكاء الاصطناعي والتسويق.",
        "تم اختيار المتدربين وتعيين مرشد لكل متدرب من الفريق المستضيف.",
        "انتهى البرنامج بعروض تقديمية من المتدربين، وحصل بعضهم على عروض عمل بعد التخرج.",
    ]),
    ("بوابة الموارد البشرية", [
        "سيتم تحديث بوابة الموارد البشرية لإضافة طلبات الخطابات الرسمية وشهادات الخبرة إلكترونياً.",
        "تم تدريب فريق الموارد البشرية على البوابة الجديدة، وسيتم الإطلاق بعد نقل البيانات القديمة.",
        "تم إطلاق البوابة الجديدة، ويمكن للموظفين طلب خطاب رسمي والحصول عليه خلال يومي عمل.",
    ]),
    ("تجديد عقد التأمين الطبي", [
        "بدأ التفاوض مع شركة التأمين على تجديد العقد السنوي، مع طلب إضافة تغطية لعلاج الأسنان.",
        "قدمت شركة التأمين عرضاً بزيادة القسط 12% مع إضافة تغطية جزئية للأسنان.",
        "تم تجديد عقد التأمين، وستُرسل تفاصيل تغطية الأسنان الجديدة لكل الموظفين بالبريد الإلكتروني.",
    ]),
    ("احتفالات رمضان", [
        "اقترحت لجنة الأنشطة تنظيم إفطار جماعي للشركة في الأسبوع الثاني من رمضان.",
        "تم حجز مكان الإفطار الجماعي وتوزيع الدعوات، مع توفير مواصلات من المقر الرئيسي.",
        "أُقيم الإفطار الجماعي بحضور أغلب الفرق، وشكرت الإدارة لجنة الأنشطة على التنظيم.",
    ]),
    ("تنظيم إجازات الصيف", [
        "طلبت الموارد البشرية من المديرين جمع خطط إجازات الصيف مبكراً لتجنب غياب أكثر من نصف أي فريق في نفس الوقت.",
        "تمت مراجعة خطط إجازات الصيف، وتم تعديل خطط فريقين لضمان استمرار تغطية دعم العملاء.",
        "تم اعتماد خطط إجازات الصيف لكل الفرق، وأي تعديل بعد ذلك يحتاج موافقة المدير المباشر.",
    ]),
]

MEETING_DATES_AR = [
    "5 يناير 2026", "19 يناير 2026", "2 فبراير 2026", "16 فبراير 2026", "2 مارس 2026", "16 مارس 2026",
    "30 مارس 2026", "13 أبريل 2026", "27 أبريل 2026", "11 مايو 2026", "25 مايو 2026", "8 يونيو 2026",
]


def meeting_notes_ar() -> dict:
    items = [(topic, texts[stage]) for stage in range(3) for topic, texts in MEETING_TOPICS_AR]
    sections = []
    for i, date in enumerate(MEETING_DATES_AR):
        (t1, x1), (t2, x2) = items[2 * i], items[2 * i + 1]
        sections.append((f"محضر اجتماع فريق الموارد البشرية - {date}", [
            "الحضور: مدير الموارد البشرية، مسؤولو التوظيف، مسؤول الرواتب، ممثل عن الإدارة المالية.",
            f"{t1}: {x1}",
            f"{t2}: {x2}",
            "هذا المحضر يسجل المناقشات فقط، ولا تتغير سياسات الشركة إلا بإصدار نسخة جديدة معتمدة من السياسة.",
        ]))
    return {"title": "محاضر اجتماعات فريق الموارد البشرية 2026", "sections": sections}


# ============================================================== case studies (EN) + product FAQ (AR)

# (customer, product, challenge, outcome, go-live in weeks). Same structure on every page: a
# realistic source of near-duplicate chunks that share product names and metric vocabulary.
CASE_STUDIES = [
    ("A mid-sized Egyptian bank", "Nexora Assist", "long waiting times on its call centre for card questions",
     "38% of card conversations are now resolved without an agent, and average waiting time fell from 6 to 2 minutes", 10),
    ("A Saudi telecom operator", "Nexora Voice", "no visibility into why customers cancel their mobile plans",
     "cancellation intent is detected in 91% of calls, and the retention team calls back within 1 hour", 12),
    ("An Egyptian insurance company", "Nexora Vision", "slow manual entry of claim forms and national IDs",
     "claim registration time fell from 3 days to 4 hours, with 97% field accuracy on IDs", 8),
    ("A UAE real-estate developer", "Nexora DocsAI", "sales staff searching hundreds of contracts and brochures",
     "sales staff find contract clauses in seconds, and legal review requests fell by 30%", 6),
    ("A Cairo e-commerce marketplace", "Nexora Assist", "a surge of order-status questions during sales seasons",
     "65% of order-status questions are answered automatically, including in Egyptian dialect", 7),
    ("A Kuwaiti bank", "Nexora Vision", "fraudulent edited salary certificates in loan applications",
     "tamper detection flagged 120 suspicious documents in the first quarter", 9),
    ("An Egyptian university", "Nexora DocsAI", "students asking the same questions about regulations",
     "the student portal answers regulation questions with citations, and helpdesk emails fell by 45%", 5),
    ("A Jordanian call-centre outsourcer", "Nexora Voice", "manual quality checks on only 2% of calls",
     "every call is now transcribed and scored, and quality coverage rose to 100%", 11),
    ("A Saudi government services portal", "Nexora Assist", "Arabic questions about permits outside office hours",
     "the assistant handles 24/7 permit questions and escalates complex cases to staff", 14),
    ("An Egyptian logistics company", "Nexora Vision", "thousands of paper delivery notes each day",
     "delivery notes are digitised within minutes of arrival at the warehouse", 6),
    ("A Qatari hospital group", "Nexora DocsAI", "clinical staff unable to find internal procedures quickly",
     "procedures are found with page-level citations, and onboarding of new nurses is faster", 10),
    ("An Egyptian microfinance company", "Nexora Voice", "collection calls without compliance monitoring",
     "compliance phrases are checked on every call, and complaints fell by 25%", 8),
    ("A Moroccan retail chain", "Nexora Assist", "customer questions in Arabic, French and English",
     "one assistant now answers in three languages and hands over to agents when needed", 9),
    ("A UAE airline catering company", "Nexora Vision", "supplier invoices in mixed Arabic and English",
     "invoice processing is automated for 85% of suppliers", 7),
    ("An Egyptian law firm", "Nexora DocsAI", "lawyers searching past memos and court decisions",
     "research time on routine questions fell by half, with links to the original memos", 6),
    ("A Saudi bank", "Nexora Voice", "long after-call work for agents writing call summaries",
     "automatic call summaries cut after-call work by 40 seconds per call", 12),
    ("An Egyptian telecom retailer", "Nexora Assist", "store staff answering the same tariff questions",
     "a staff-facing assistant answers tariff questions in store, and training time dropped", 5),
    ("A Bahraini insurance broker", "Nexora Vision", "manual extraction of vehicle registration documents",
     "motor policies are issued the same day for 80% of applications", 8),
    ("An Egyptian pharmaceutical company", "Nexora DocsAI", "regulatory teams searching long dossiers",
     "regulatory questions are answered with citations to dossier pages", 9),
    ("A Lebanese bank", "Nexora Assist", "a small contact-centre team with growing digital channels",
     "the assistant contains 50% of web chats, letting the team focus on complex requests", 8),
    ("An Egyptian ride-hailing start-up", "Nexora Voice", "driver support calls in many dialects",
     "dialect-aware transcription reduced misrouted calls by 35%", 6),
    ("A Saudi education ministry project", "Nexora DocsAI", "teachers searching circulars from many years",
     "teachers find the latest valid circular first, with older versions clearly marked", 13),
    ("An Egyptian real-estate broker", "Nexora Vision", "contracts and IDs scanned at different qualities",
     "contract onboarding time fell from 2 days to 3 hours", 7),
    ("A Kuwaiti telecom operator", "Nexora Assist", "billing disputes reaching agents late in the month",
     "billing questions are resolved in chat, and disputes reaching agents fell by 28%", 10),
    ("An Omani bank", "Nexora Voice", "no transcripts for regulatory audits of sales calls",
     "every sales call has a searchable transcript kept for the audit period", 11),
    ("An Egyptian food-delivery company", "Nexora Assist", "refund requests overwhelming the support team",
     "refund requests are pre-checked by the assistant, and handling time fell by 30%", 6),
    ("A UAE logistics free-zone operator", "Nexora Vision", "customs documents in several layouts",
     "customs documents are extracted with 95% accuracy across 14 layouts", 9),
    ("An Egyptian engineering consultancy", "Nexora DocsAI", "engineers searching standards and past tenders",
     "tender teams reuse past answers with citations, and bid preparation is faster", 8),
    ("A Saudi retail bank", "Nexora Assist", "Arabic customers preferring WhatsApp over the mobile app",
     "WhatsApp conversations grew threefold while agent workload stayed flat", 12),
    ("An Egyptian hospital", "Nexora Voice", "appointment calls with long hold times",
     "appointment calls are transcribed and tagged, and hold times fell by 20%", 7),
]


def case_studies() -> dict:
    sections: list = []
    for i, (customer, product, challenge, outcome, weeks) in enumerate(CASE_STUDIES, start=1):
        if i > 1:
            sections.append("PAGE_BREAK")
        sections.append((f"Case study {i}: {customer} and {product}", [
            f"Challenge: {customer} faced {challenge}. The team evaluated several vendors and chose {product} "
            f"because of its Arabic support and its deployment options.",
            f"Solution and results: the project went live in {weeks} weeks with the Nexora implementation team. "
            f"After go-live, {outcome}. The customer has agreed to be referenced anonymously.",
        ]))
    return {"title": "Nexora Tech - Customer Case Studies (2025-2026)", "sections": sections}


PRODUCTS_AR = {
    "Nexora Assist": ("نكسورا أسيست", "مساعد محادثة يدعم العربية أولاً لفرق خدمة العملاء في البنوك والاتصالات والتجزئة"),
    "Nexora Vision": ("نكسورا فيجن", "خدمة لفهم المستندات واستخراج البيانات من بطاقات الهوية والفواتير والنماذج العربية والإنجليزية"),
    "Nexora DocsAI": ("نكسورا دوكس", "منتج للبحث والإجابة عن الأسئلة من مستندات الشركة الداخلية مع ذكر المصدر"),
    "Nexora Voice": ("نكسورا فويس", "تحويل الكلام العربي إلى نص وتحليل المكالمات لمراكز الاتصال"),
}


def product_faq_ar() -> dict:
    sections = []
    for p in PRODUCTS:
        ar_name, what = PRODUCTS_AR[p["name"]]
        sections += [
            (f"{ar_name}: ما هو المنتج؟", [f"{ar_name} ({p['name']}) هو {what}، ويُباع كاشتراك شهري بثلاث باقات."]),
            (f"{ar_name}: حدود الاستخدام", [
                f"تسمح واجهة البرمجة (API) بـ {p['rpm_starter']} طلباً في الدقيقة لكل مفتاح في الباقة الأساسية (Starter) "
                f"و{p['rpm_business']} طلباً في الدقيقة في باقة الأعمال (Business)، وما يزيد على ذلك يُرفض برمز الخطأ 429."]),
            (f"{ar_name}: اتفاقية مستوى الخدمة", [
                f"تلتزم الشركة بنسبة إتاحة شهرية قدرها {p['sla']}، وإذا قلت الإتاحة عن ذلك يحصل العميل على خصم "
                f"{p['credit']} من الرسوم الشهرية في الفاتورة التالية."]),
            (f"{ar_name}: الاحتفاظ بالبيانات", [
                f"يحتفظ {ar_name} ببيانات العميل لمدة {p['retention']} يوماً لأغراض معالجة الأعطال ثم تُحذف، ولا تُستخدم "
                f"في تدريب النماذج المشتركة إلا بموافقة كتابية من العميل."]),
            (f"{ar_name}: أحدث إصدار", [
                f"أحدث إصدار من {ar_name} هو {p['releases'][0][0]}، وصدر في {p['releases'][0][1]}."]),
        ]
    return {"title": "الأسئلة الشائعة عن منتجات نكسورا", "sections": sections}


# ============================================================== registry

# doc_type: policy | sop | guide | product_sheet | faq | meeting_notes | case_study
# status:   active | draft | superseded
def _meta(title, department, language, doc_type, confidentiality="internal", roles=None, status="active"):
    return {"title": title, "department": department, "language": language, "confidentiality": confidentiality,
            "allowed_roles": roles or EVERYONE, "doc_type": doc_type, "status": status}


DOCUMENTS = {
    "hr_policy_2024_superseded_en.pdf": (HR_2024, _meta("Human Resources Policy 2024 (superseded)", "HR", "en", "policy",
                                                        status="superseded")),
    "travel_expense_policy_2025_superseded_en.pdf": (TRAVEL_2025, _meta(
        "Travel and Expense Policy 2025 (superseded)", "Finance", "en", "policy", roles=["manager", "finance", "admin"],
        status="superseded")),
    "travel_expense_policy_2027_draft_en.pdf": (TRAVEL_DRAFT_2027, _meta(
        "Travel and Expense Policy 2027 (draft)", "Finance", "en", "policy", roles=["manager", "finance", "admin"],
        status="draft")),
    "salary_bands_2025_superseded_en.pdf": (SALARY_2025, _meta(
        "Salary Bands 2025 (superseded)", "HR", "en", "policy", "restricted", ["hr", "admin"], status="superseded")),
    "incentives_policy_2024_superseded_ar.docx": (INCENTIVES_2024_AR, _meta(
        "لائحة الحوافز والمكافآت 2024 (ملغاة)", "HR", "ar", "policy", status="superseded")),
    "onboarding_guide_dubai_ar.docx": (DUBAI_AR, _meta("دليل الموظف الجديد - فرع دبي", "HR", "ar", "guide")),
    "procurement_policy_en.pdf": (PROCUREMENT_EN, _meta("Procurement Policy", "Finance", "en", "policy")),
    "procurement_procedures_ar.docx": (PROCUREMENT_AR, _meta("إجراءات المشتريات", "Finance", "ar", "sop")),
    "legal_contracts_guide_en.pdf": (LEGAL_EN, _meta("Legal and Contracts Guide", "Legal", "en", "guide")),
    "engineering_handbook_en.pdf": (ENGINEERING_EN, _meta("Engineering Handbook", "Engineering", "en", "sop")),
    "customer_support_sop_en.pdf": (SUPPORT_EN, _meta("Customer Support SOPs", "Support", "en", "sop")),
    "customer_support_sop_ar.docx": (SUPPORT_AR, _meta("إجراءات دعم العملاء", "Support", "ar", "sop")),
    **{p["file"]: (product_doc(p), _meta(f"{p['name']} Product Sheet", "Product", "en", "product_sheet")) for p in PRODUCTS},
    "meeting_notes_leadership_2026_en.pdf": (meeting_notes(), _meta(
        "Leadership Meeting Notes 2026", "Management", "en", "meeting_notes", roles=["manager", "hr", "finance", "admin"])),
    "meeting_notes_hr_2026_ar.docx": (meeting_notes_ar(), _meta(
        "محاضر اجتماعات الموارد البشرية 2026", "HR", "ar", "meeting_notes", roles=["hr", "admin"])),
    "customer_case_studies_en.pdf": (case_studies(), _meta("Customer Case Studies", "Sales", "en", "case_study")),
    "product_faq_ar.docx": (product_faq_ar(), _meta("الأسئلة الشائعة عن منتجات نكسورا", "Product", "ar", "faq")),
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for filename, (content, meta) in DOCUMENTS.items():
        path = OUT_DIR / filename
        if "--manifest-only" not in sys.argv:  # see generate_company_docs.py: avoids binary churn
            (write_pdf if filename.endswith(".pdf") else write_docx)(path, content)
        manifest[filename] = meta
        print(f"wrote data/raw_extended/{filename}")
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote data/raw_extended/manifest.json ({len(manifest)} documents)")


if __name__ == "__main__":
    main()
