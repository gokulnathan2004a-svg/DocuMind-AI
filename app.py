%%writefile app.py

import streamlit as st
import pymupdf
import docx
import pandas as pd
import re
import hashlib
import pytesseract
import io
import json

from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# PAGE CONFIGURATION
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocuMind AI")
st.subheader("Intelligent Document Understanding and Workflow System")

st.write(
    "Upload your document to extract information, "
    "generate summaries and validate document details."
)


# DOCUMENT UPLOAD
uploaded_file = st.file_uploader(
    "Upload your document",
    type=["pdf", "docx", "txt"]
)


# 1. TEXT EXTRACTION WITH OCR AND ERROR HANDLING
def extract_text(file):

    try:
        text = ""

        if file.name.lower().endswith(".pdf"):

            pdf = pymupdf.open(
                stream=file.getvalue(),
                filetype="pdf"
            )

            try:
                for page_number, page in enumerate(pdf):

                    try:
                        page_text = page.get_text().strip()

                        if page_text:
                            text += page_text + "\n"

                        else:
                            pix = page.get_pixmap(dpi=200)

                            image = Image.open(
                                io.BytesIO(pix.tobytes("png"))
                            )

                            ocr_text = pytesseract.image_to_string(
                                image,
                                lang="eng"
                            )

                            text += ocr_text + "\n"

                    except Exception as e:
                        st.warning(
                            f"Page {page_number + 1} processing error: {e}"
                        )

            finally:
                pdf.close()

        elif file.name.lower().endswith(".docx"):

            document = docx.Document(
                io.BytesIO(file.getvalue())
            )

            for paragraph in document.paragraphs:
                text += paragraph.text + "\n"

        elif file.name.lower().endswith(".txt"):

            text = file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

        return text

    except Exception as e:

        st.error(f"Document Extraction Error: {e}")
        return ""


# 2. ML MODEL TRAINING WITH ERROR HANDLING
@st.cache_resource
def load_ml_model():

    try:

        df = pd.read_csv("training_data.csv")
      
        if not {"text", "label"}.issubset(df.columns):
            raise ValueError(
                "Dataset must contain text and label columns."
            )

        df = df.dropna(subset=["text", "label"])

        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(str)

        if df.empty:
            raise ValueError("Training dataset is empty.")

        if df["label"].nunique() < 2:
            raise ValueError(
                "At least two document categories are required."
            )

        model = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("classifier", LogisticRegression(max_iter=1000))
        ])

        model.fit(
            df["text"],
            df["label"]
        )

        return model

    except FileNotFoundError:

        st.error("training_data.csv file not found.")
        return None

    except Exception as e:

        st.error(f"ML Model Error: {e}")
        return None


ml_model = load_ml_model()


# 3. ML DOCUMENT CLASSIFICATION
def classify_document(text):

    try:

        if not text.strip() or ml_model is None:
            return "Unable to Classify"

        prediction = ml_model.predict([text])

        return prediction[0]

    except Exception as e:

        st.error(f"Classification Error: {e}")
        return "Unable to Classify"


# 4. ADVANCED INFORMATION EXTRACTION
def extract_information(text):

    information = {}

    # EMAIL
    emails = re.findall(
        r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',
        text
    )

    information["Email"] = emails

    # PHONE
    phones = re.findall(
        r'(?:\+91[-\s]?)?[6-9]\d{9}',
        text
    )

    information["Phone"] = phones

    # DATE
    dates = re.findall(
        r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
        text
    )

    information["Date"] = dates

    # AMOUNT
    amounts = re.findall(
        r'(?:₹|Rs\.?|INR)\s?[\d,]+(?:\.\d{1,2})?',
        text,
        re.IGNORECASE
    )

    information["Amount"] = amounts

    # SKILLS
    skills_list = [
        "Python", "SQL", "Java",
        "Machine Learning", "Pandas",
        "Excel", "Power BI", "HTML",
        "CSS", "JavaScript"
    ]

    found_skills = [
        skill for skill in skills_list
        if re.search(
            r'\b' + re.escape(skill) + r'\b',
            text,
            re.IGNORECASE
        )
    ]

    information["Skills"] = found_skills

    return information


# 5. DOCUMENT PROCESSING
if uploaded_file is not None:

    text = extract_text(uploaded_file)

    st.success("Document uploaded successfully!")

    if not text.strip():

        st.warning(
            "No text could be extracted from this document."
        )

    else:

        # 1. DOCUMENT CLASSIFICATION
        document_type = classify_document(text)

        st.header("1. Document Classification")

        st.success(
            f"Document Type: {document_type}"
        )


        # 2. EXTRACTED DOCUMENT TEXT
        st.header("2. Extracted Document Text")

        st.text_area(
            "Document Content",
            text,
            height=200
        )


        # 3. DOCUMENT SUMMARY
        st.header("3. Document Summary")

        sentences = re.split(
            r'(?<=[.!?])\s+',
            text
        )

        sentences = [
            s.strip() for s in sentences if s.strip()
        ]

        summary = " ".join(sentences[:3])

        st.write(
            summary if summary else "No summary available."
        )


        # 4. ADVANCED INFORMATION EXTRACTION
        st.header("4. Information Extraction")

        information = extract_information(text)

        for key, value in information.items():

            st.write(
                f"**{key}:**",
                ", ".join(value) if value else "Not Found"
            )


        # 5. DOCUMENT VALIDATION
        st.header("5. Document Validation")

        issues = []

        if not information["Email"]:
            issues.append("Email missing or invalid")

        if not information["Phone"]:
            issues.append("Phone missing or invalid")

        if not re.search(
            r'(?i)(B\.?Sc|B\.?Tech|M\.?Sc|M\.?Tech|Bachelor|Master|Degree)',
            text
        ):
            issues.append("Education details missing")

        if not re.search(r'(?i)skills', text):
            issues.append("Skills section missing")

        if issues:

            st.warning("Document needs human review.")

            for issue in issues:
                st.write("- ", issue)

        else:

            st.success(
                "No missing fields detected by basic validation."
            )


        # 6. HUMAN REVIEW AND APPROVAL WORKFLOW
        st.header("6. Human Review & Approval Workflow")

        st.write(
            "Review the extracted document information before approval."
        )

        st.subheader("Extracted Information Review")

        for key, value in information.items():

            st.write(
                f"**{key}:**",
                ", ".join(value) if value else "Not Found"
            )

        review_confirmed = st.checkbox(
            "I have reviewed the extracted information."
        )

        if st.button("Approve Document"):

            if review_confirmed:

                review_record = {
                    "file_name": uploaded_file.name,
                    "document_type": document_type,
                    "extracted_information": information,
                    "review_status": "Approved"
                }

                st.success(
                    "Document successfully approved!"
                )

                report_json = json.dumps(
                    review_record,
                    indent=4
                )

                st.download_button(
                    label="Download Approved Record",
                    data=report_json,
                    file_name="Approved_Document.json",
                    mime="application/json"
                )

            else:

                st.warning(
                    "Please review the information before approval."
                )


        # 7. ASK YOUR DOCUMENT
        st.header("7. Ask Your Document")

        question = st.text_input(
            "Enter your question"
        )

        if st.button("Get Answer"):

            if question.strip():

                matching_sentences = [
                    sentence for sentence in sentences
                    if any(
                        word.lower() in sentence.lower()
                        for word in question.split()
                        if len(word) > 2
                    )
                ]

                if matching_sentences:
                    st.write(matching_sentences[0])

                else:
                    st.info("No matching information found.")

            else:
                st.warning("Please enter your question.")


        # 8. DOCUMENT INFORMATION
        st.header("8. Document Information")

        file_hash = hashlib.sha256(
            uploaded_file.getvalue()
        ).hexdigest()

        st.write("File Name:", uploaded_file.name)
        st.write("File Size:", f"{uploaded_file.size} bytes")
        st.write("SHA-256:", file_hash)


        # 9. DOWNLOAD DOCUMENT REPORT
        st.header("9. Download Document Report")

        report = f"""
DOCUMIND AI - DOCUMENT ANALYSIS REPORT

File Name: {uploaded_file.name}

Document Type: {document_type}

Extracted Information:
{information}

Summary:
{summary}

Validation Results:
{chr(10).join(issues) if issues else "No missing fields detected"}

SHA-256:
{file_hash}
"""

        st.download_button(
            label="Download Report",
            data=report,
            file_name="DocuMind_Report.txt",
            mime="text/plain"
        )


        # 12. EXPORT EXTRACTED INFORMATION (CSV AND EXCEL)
        st.header("12. Export Extracted Information")

        export_rows = []

        for key, value in information.items():
            if isinstance(value, list):
                extracted_value = ", ".join(map(str, value)) if value else "Not Found"
            else:
                extracted_value = str(value)

            export_rows.append({
                "Field": key,
                "Extracted Information": extracted_value
            })

        export_df = pd.DataFrame(export_rows)

        # CSV Download
        csv_data = export_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Extracted Data (CSV)",
            data=csv_data,
            file_name="DocuMind_Extracted_Data.csv",
            mime="text/csv"
        )

        # Excel Download
        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Extracted Data")

        st.download_button(
            label="Download Extracted Data (Excel)",
            data=excel_buffer.getvalue(),
            file_name="DocuMind_Extracted_Data.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        # 13. FINAL PROJECT PDF REPORT

        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table
        )
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors

        st.header("13. Final Project PDF Report")

        pdf_buffer = io.BytesIO()

        pdf = SimpleDocTemplate(
            pdf_buffer,
            pagesize=A4
        )

        styles = getSampleStyleSheet()
        elements = []

        elements.append(
            Paragraph("DocuMind AI - Final Project Report",
                      styles["Title"])
        )

        elements.append(Spacer(1, 20))

        elements.append(
            Paragraph("Document Analysis Results",
                      styles["Heading2"])
        )

        report_data = [
            ["Field", "Actual Result"],
            ["File Name", uploaded_file.name],
            ["Document Type", str(document_type)],
            ["Summary", str(summary)],
            ["Validation", ", ".join(issues) if issues else "No issues detected"],
            ["SHA-256", file_hash]
        ]

        for key, value in information.items():
            report_data.append([
                key,
                ", ".join(map(str, value)) if value else "Not Found"
            ])

        table = Table(report_data, colWidths=[130, 350])

        table.setStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 7)
        ])

        elements.append(table)

        elements.append(Spacer(1, 20))

        elements.append(
            Paragraph("Limitations and Human Review",
                      styles["Heading2"])
        )

        elements.append(
            Paragraph(
                "The extracted information must be verified by a human "
                "before making important decisions.",
                styles["BodyText"]
            )
        )

        pdf.build(elements)

        st.download_button(
            label="Download Final Project PDF Report",
            data=pdf_buffer.getvalue(),
            file_name="DocuMind_AI_Final_Report.pdf",
            mime="application/pdf"
        )

        st.success("Document processing completed!")


# 10. LIMITATIONS AND ETHICAL CONSIDERATIONS

st.header("10. Limitations & Ethical Considerations")

st.subheader("System Limitations")

limitations = ["OCR may not extract text accurately from unclear scanned documents.",
    "ML classification accuracy depends on the quality and size of training data.",
    "Information extraction may miss details if document formats are different.",
    "The summary may not contain every important document detail.",
    "Document Q&A uses keyword matching and may not understand complex questions."]

for item in limitations:
    st.write("•", item)


st.subheader("Ethical Considerations")

ethical_points = ["User documents may contain confidential information.",
    "Documents should be processed only with proper permission.",
    "Extracted information must be checked before making decisions.",
    "The system should not be treated as a replacement for human judgment.",
    "Sensitive document data should not be shared unnecessarily."]

for item in ethical_points:
    st.write("•", item)


st.subheader("Human Review")

st.info("All extracted information and AI-generated results "
    "should be verified by an authorised human before final approval.")

st.success("Limitations and Ethical Considerations section completed!")



# 11. FINAL PROJECT REPORT

st.header("11. Final Project Report")

st.write("Generate and download the DocuMind AI project report.")

project_report = """
DOCUMIND AI
Intelligent Document Understanding and Workflow System

1. PROJECT OVERVIEW

DocuMind AI is an intelligent document processing system
that extracts and organizes information from PDF, DOCX
and TXT documents.

2. PROBLEM STATEMENT

Manually reading large volumes of documents takes time.
Important information may be missed during manual processing.

3. PROJECT OBJECTIVES

- Upload different document formats.
- Extract text using Python and OCR.
- Classify documents using Machine Learning.
- Extract important information.
- Generate document summaries.
- Validate extracted information.
- Provide human review and approval.
- Generate downloadable reports.

4. TECHNOLOGIES USED

- Python
- Streamlit
- Machine Learning
- Natural Language Processing techniques
- Tesseract OCR
- Pandas
- Scikit-learn
- PyMuPDF
- Python-docx

5. SYSTEM MODULES

- Document Upload
- Text Extraction
- OCR Processing
- ML Document Classification
- Information Extraction
- Document Summary
- Document Validation
- Human Review and Approval
- Document Question Answering
- Report Generation

6. MODEL EVALUATION

The document classification model is evaluated using
accuracy, precision, recall and F1-score.

Actual evaluation results should be added here after
checking the model evaluation output.

7. LIMITATIONS

- OCR accuracy depends on document quality.
- Classification depends on training data.
- Information extraction may miss some details.
- Keyword-based Q&A has limited understanding.

8. ETHICAL CONSIDERATIONS

- Protect confidential document information.
- Process documents with proper permission.
- Verify extracted information manually.
- Keep human approval in the final workflow.

9. CONCLUSION

DocuMind AI provides an intelligent workflow for
document extraction, classification, information
processing and human review.

The system aims to reduce manual document-processing
efforts and improve information accessibility.
"""

st.download_button(
    label="Download Final Project Report",
    data=project_report,
    file_name="DocuMind_AI_Final_Report.txt",
    mime="text/plain")

st.success("Final project report is ready to download!")
