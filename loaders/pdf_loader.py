import fitz
from langchain_core.documents import Document


class PDFLoader:

    @staticmethod
    def load_pdf(pdf_path: str):

        documents = []

        pdf = fitz.open(pdf_path)

        print("PDF opened successfully")
        print("Total pages:", len(pdf))

        for page_number, page in enumerate(pdf):

            text = page.get_text("text")

            if text and text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": pdf_path,
                            "page": page_number + 1
                        }
                    )
                )

        pdf.close()

        print(
            "Pages with extracted text:",
            len(documents)
        )

        return documents