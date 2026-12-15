"""Generate the internal documents of the fictional company "Nexora Tech".

English policies are written as PDF (reportlab), Arabic policies as DOCX
(python-docx keeps Arabic text clean for extraction). A manifest.json holds
the metadata every document carries into the vector store: department,
confidentiality and which roles may read it (used for RBAC in Week 3).

Usage:
    python scripts/generate_company_docs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# --------------------------------------------------------------------------
# Document contents. A list item that is the string "PAGE_BREAK" starts a new
# PDF page, so page-level citations are meaningful.
# --------------------------------------------------------------------------

HR_POLICY = {
    "title": "Nexora Tech - Human Resources Policy (v3.2, 2026)",
    "sections": [
        ("1. Working Hours", [
            "Standard working hours at Nexora Tech are Sunday to Thursday, 9:00 AM to 5:00 PM (Cairo time), "
            "with a one-hour lunch break. Core collaboration hours are 11:00 AM to 3:00 PM; all employees "
            "must be reachable during core hours.",
            "Flexible start: employees may start any time between 8:00 AM and 10:30 AM, provided they complete "
            "8 working hours per day.",
        ]),
        ("2. Remote Work", [
            "Employees who have completed their probation period may work remotely up to 2 days per week. "
            "Remote days must be registered on the HR portal by Thursday of the previous week.",
            "Fully remote arrangements require written approval from the department head and the HR Director "
            "and are reviewed every 6 months.",
        ]),
        "PAGE_BREAK",
        ("3. Annual Leave", [
            "Employees with less than 10 years of total experience are entitled to 21 working days of paid "
            "annual leave per year. Employees with 10 years or more of total experience, or aged 50 and above, "
            "are entitled to 30 working days.",
            "During the first 6 months of employment (probation), employees accrue leave but may not use more "
            "than 5 days. Up to 7 unused days may be carried over to the next year; carried-over days expire on "
            "March 31.",
            "Leave requests of 3 days or more must be submitted at least 14 days in advance through the HR portal.",
        ]),
        ("4. Sick Leave", [
            "Sick leave of up to 2 consecutive days does not require a medical certificate. Sick leave of 3 days "
            "or more requires a medical certificate submitted within 48 hours of returning to work.",
            "Employees receive full pay for the first 30 days of sick leave per year and 75% of pay for the "
            "following 60 days.",
        ]),
        "PAGE_BREAK",
        ("5. Parental Leave", [
            "Female employees are entitled to 4 months of fully paid maternity leave. Male employees are entitled "
            "to 10 working days of fully paid paternity leave, to be used within 3 months of the child's birth.",
        ]),
        ("6. Probation", [
            "All new hires have a probation period of 3 months. Either party may end the contract during probation "
            "with 7 days notice. After probation, the notice period is 1 month for individual contributors and "
            "2 months for managers.",
        ]),
    ],
}

IT_SECURITY = {
    "title": "Nexora Tech - Information Security Policy (v2.0)",
    "sections": [
        ("1. Passwords and Authentication", [
            "Passwords must be at least 14 characters long and must not be reused across systems. Passwords for "
            "company accounts must be changed every 180 days.",
            "Multi-factor authentication (MFA) is mandatory for email, the VPN, GitHub and the cloud console. "
            "Approved MFA methods are an authenticator app or a hardware key; SMS codes are not accepted.",
        ]),
        ("2. Devices", [
            "Only company-issued laptops may access production systems. Laptops must have full-disk encryption "
            "enabled and must lock automatically after 5 minutes of inactivity.",
            "Personal phones may access company email only through the approved mobile device management (MDM) app.",
        ]),
        "PAGE_BREAK",
        ("3. Remote Access", [
            "All access to internal systems from outside the office must go through the company VPN. Public Wi-Fi "
            "may only be used with the VPN connected.",
        ]),
        ("4. Data Classification", [
            "Company data has four levels: Public, Internal, Confidential and Restricted. Customer data and salary "
            "data are Restricted and must never be pasted into external AI tools or personal storage.",
        ]),
        ("5. Incident Reporting", [
            "Any suspected security incident, including a lost laptop or a phishing email that was clicked, must be "
            "reported to security@nexora.example within 1 hour of discovery. The Security team responds to "
            "critical incidents within 30 minutes, 24/7.",
        ]),
    ],
}

TRAVEL_EXPENSE = {
    "title": "Nexora Tech - Travel and Expense Policy (Finance, 2026)",
    "sections": [
        ("1. Approval", [
            "All business travel must be approved in advance by the employee's line manager. International travel "
            "additionally requires approval from the Finance Director.",
        ]),
        ("2. Daily Allowances", [
            "Domestic travel within Egypt: a daily allowance of 1,500 EGP covers meals and local transport. "
            "International travel: a daily allowance of 90 USD, or 120 USD for travel to the Gulf countries "
            "and Europe.",
            "Hotel limits are 3,500 EGP per night domestically and 180 USD per night internationally.",
        ]),
        "PAGE_BREAK",
        ("3. Flights", [
            "Economy class is the default for all employees. Business class is allowed only for flights longer "
            "than 6 hours and only for directors and above.",
        ]),
        ("4. Expense Claims", [
            "Expense claims must be submitted on the Finance portal within 30 days of the trip with original "
            "receipts. Claims submitted after 60 days will not be reimbursed. Reimbursements are paid with the "
            "next monthly payroll.",
        ]),
    ],
}

SALARY_BANDS = {
    "title": "Nexora Tech - Salary Bands 2026 (RESTRICTED - HR only)",
    "sections": [
        ("1. Engineering Bands (monthly gross, EGP)", [
            "Junior AI Engineer (L1): 25,000 - 35,000 EGP. AI Engineer (L2): 40,000 - 60,000 EGP. "
            "Senior AI Engineer (L3): 70,000 - 100,000 EGP. Staff Engineer (L4): 110,000 - 150,000 EGP.",
        ]),
        ("2. Annual Review", [
            "Salaries are reviewed every January. The 2026 merit budget is 18% of the engineering payroll. "
            "An employee rated 'Exceeds Expectations' receives an increase between 20% and 30%.",
        ]),
    ],
}

# Arabic documents (DOCX). Headings are bold paragraphs, matching how real
# Egyptian company documents are usually written in Word.
INCENTIVES_AR = {
    "title": "لائحة الحوافز والمكافآت - شركة نكسورا تك",
    "sections": [
        ("أولاً: المكافأة السنوية", [
            "تُصرف مكافأة سنوية في شهر مارس من كل عام بناءً على تقييم الأداء السنوي ونتائج الشركة.",
            "قيمة المكافأة: راتب شهر واحد للتقييم «يلبي التوقعات»، وراتب شهرين للتقييم «يفوق التوقعات»، "
            "ولا تُصرف مكافأة للتقييم «أقل من المتوقع».",
            "يُشترط لاستحقاق المكافأة أن يكون الموظف قد أمضى 6 أشهر على الأقل في الشركة حتى 31 ديسمبر.",
        ]),
        ("ثانياً: حافز ترشيح الموظفين", [
            "يحصل الموظف الذي يرشح مرشحاً يتم تعيينه على حافز ترشيح قدره 10,000 جنيه مصري للوظائف التقنية "
            "و5,000 جنيه مصري للوظائف غير التقنية.",
            "يُصرف الحافز بعد إتمام الموظف الجديد فترة الاختبار (3 أشهر) بنجاح.",
        ]),
        ("ثالثاً: بدل التعلم والتطوير", [
            "يحق لكل موظف بدل تعلم سنوي قدره 20,000 جنيه مصري لحضور الدورات والشهادات المهنية والمؤتمرات.",
            "يجب الحصول على موافقة المدير المباشر قبل التسجيل، ويُصرف البدل بعد تقديم ما يثبت إتمام الدورة.",
        ]),
        ("رابعاً: بدل العمل الإضافي", [
            "يُحتسب العمل الإضافي بأجر الساعة مضروباً في 1.5 أيام العمل العادية، وفي 2 أيام الجمعة والعطلات الرسمية.",
            "لا يُستحق أجر العمل الإضافي إلا إذا تمت الموافقة عليه مسبقاً من المدير المباشر.",
        ]),
    ],
}

ONBOARDING_AR = {
    "title": "دليل الموظف الجديد - شركة نكسورا تك",
    "sections": [
        ("نبذة عن الشركة", [
            "نكسورا تك شركة مصرية لتطوير حلول الذكاء الاصطناعي للشركات، تأسست عام 2019 ومقرها الرئيسي "
            "في الشيخ زايد، ولها فرع في دبي.",
        ]),
        ("الأسبوع الأول", [
            "في اليوم الأول يستلم الموظف اللابتوب وبطاقة الدخول من قسم تكنولوجيا المعلومات في الدور الثالث.",
            "يجب على الموظف الجديد تفعيل التحقق الثنائي وحضور جلسة التوعية الأمنية خلال أول 5 أيام عمل.",
            "يتم تعيين زميل مرشد (Buddy) لكل موظف جديد لمدة شهر لمساعدته في التعرف على الفريق والأنظمة.",
        ]),
        ("التواصل الداخلي", [
            "قناة التواصل الرسمية هي Slack، والبريد الإلكتروني للتواصل مع العملاء فقط.",
            "يُعقد اجتماع عام لكل الشركة (All-hands) أول يوم أحد من كل شهر الساعة 12 ظهراً.",
        ]),
        ("المزايا", [
            "يشمل التأمين الطبي الموظف وزوجه وأبناءه، ويبدأ من أول يوم عمل.",
            "توفر الشركة اشتراكاً في الجيم بخصم 50% ووجبة غداء مجانية يومي الأحد والأربعاء.",
        ]),
    ],
}

# filename -> (content, metadata)
DOCUMENTS = {
    "hr_policy_en.pdf": (HR_POLICY, {
        "title": "Human Resources Policy", "department": "HR", "language": "en",
        "confidentiality": "internal", "allowed_roles": ["employee", "manager", "hr", "finance", "admin"],
        "doc_type": "policy", "status": "active",
    }),
    "it_security_policy_en.pdf": (IT_SECURITY, {
        "title": "Information Security Policy", "department": "IT", "language": "en",
        "confidentiality": "internal", "allowed_roles": ["employee", "manager", "hr", "finance", "admin"],
        "doc_type": "policy", "status": "active",
    }),
    "travel_expense_policy_en.pdf": (TRAVEL_EXPENSE, {
        "title": "Travel and Expense Policy", "department": "Finance", "language": "en",
        "confidentiality": "internal", "allowed_roles": ["manager", "finance", "admin"],
        "doc_type": "policy", "status": "active",
    }),
    "salary_bands_2026_en.pdf": (SALARY_BANDS, {
        "title": "Salary Bands 2026", "department": "HR", "language": "en",
        "confidentiality": "restricted", "allowed_roles": ["hr", "admin"],
        "doc_type": "policy", "status": "active",
    }),
    "incentives_policy_ar.docx": (INCENTIVES_AR, {
        "title": "لائحة الحوافز والمكافآت", "department": "HR", "language": "ar",
        "confidentiality": "internal", "allowed_roles": ["employee", "manager", "hr", "finance", "admin"],
        "doc_type": "policy", "status": "active",
    }),
    "onboarding_guide_ar.docx": (ONBOARDING_AR, {
        "title": "دليل الموظف الجديد", "department": "HR", "language": "ar",
        "confidentiality": "internal", "allowed_roles": ["employee", "manager", "hr", "finance", "admin"],
        "doc_type": "guide", "status": "active",
    }),
}


def write_pdf(path: Path, doc: dict) -> None:
    styles = getSampleStyleSheet()
    story = [Paragraph(doc["title"], styles["Title"]), Spacer(1, 12)]
    for item in doc["sections"]:
        if item == "PAGE_BREAK":
            story.append(PageBreak())
            continue
        heading, paragraphs = item
        story.append(Paragraph(heading, styles["Heading2"]))
        for p in paragraphs:
            story.append(Paragraph(p, styles["BodyText"]))
            story.append(Spacer(1, 6))
    SimpleDocTemplate(str(path), pagesize=A4, title=doc["title"]).build(story)


def _rtl(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    paragraph.paragraph_format._element.get_or_add_pPr().set(qn("w:bidi"), "1")


def write_docx(path: Path, doc: dict) -> None:
    d = Document()
    title = d.add_heading(doc["title"], level=0)
    _rtl(title)
    for heading, paragraphs in doc["sections"]:
        h = d.add_heading(heading, level=1)
        _rtl(h)
        for p in paragraphs:
            _rtl(d.add_paragraph(p))
    d.save(str(path))


def main() -> None:
    # --manifest-only rewrites manifest.json without touching the PDFs / DOCX (reportlab stamps a
    # creation date into every PDF, so regenerating them churns binary files for no content change)
    manifest_only = "--manifest-only" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for filename, (content, meta) in DOCUMENTS.items():
        path = OUT_DIR / filename
        if manifest_only:
            pass
        elif filename.endswith(".pdf"):
            write_pdf(path, content)
        else:
            write_docx(path, content)
        manifest[filename] = meta
        print(f"wrote {path.relative_to(OUT_DIR.parent.parent)}")
    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("wrote data/raw/manifest.json")


if __name__ == "__main__":
    main()
