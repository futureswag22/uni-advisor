import re
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

POLICIES_DIR = Path(__file__).parent / "data" / "policies"
CHROMA_DIR = Path(__file__).parent / "chroma_db"

# Documented RAG parameters (useful for the project report & discussion)
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50
TOP_K = 3
EMBEDDING_MODEL = "models/gemini-embedding-001"

SAMPLE_POLICIES = {
    "01_attendance_policy.txt": (
        "University Attendance Policy\n"
        "Students must attend at least 75% of all scheduled lectures and labs for each course.\n"
        "If a student's unexcused absence exceeds 25%, they will be barred from sitting the final exam "
        "and will receive a DN (Denied) grade, which counts as 0.0 in GPA calculations.\n"
        "Medical absences require an official hospital report submitted to Student Affairs within 5 working days."
    ),
    "02_grading_scale.txt": (
        "University Grading Scale\n"
        "The university uses a 4.0 GPA scale:\n"
        "A = 4.0 (90-100%), A- = 3.7 (85-89%), B+ = 3.3 (80-84%), B = 3.0 (75-79%),\n"
        "B- = 2.7 (70-74%), C+ = 2.3 (65-69%), C = 2.0 (60-64%), C- = 1.7 (55-59%),\n"
        "D+ = 1.3 (53-54%), D = 1.0 (50-52%), F = 0.0 (Below 50%).\n"
        "The minimum passing grade for any undergraduate course is D (50%)."
    ),
    "03_add_drop_deadlines.txt": (
        "Course Add and Drop Deadlines\n"
        "Students may add or drop courses without academic penalty during the first two weeks of the semester.\n"
        "Adding a course after Week 2 requires written approval from the Academic Advisor and Department Chair.\n"
        "Dropped courses during the add/drop period do not appear on the student's official transcript."
    ),
    "04_academic_probation.txt": (
        "Academic Probation and Standing\n"
        "A student is placed on Academic Probation if their cumulative GPA falls below 2.0.\n"
        "Students on probation are limited to registering a maximum of 12 credit hours per semester "
        "and must meet with their academic advisor before registration.\n"
        "Four consecutive semesters on probation may result in academic dismissal."
    ),
    "05_exam_excuses.txt": (
        "Final Exam Excuses and Make-up Exams\n"
        "Students who miss a final exam due to an emergency or medical condition must submit an official "
        "excuse request to the Faculty Vice Dean within 48 hours of the exam date.\n"
        "If approved, the student receives an Incomplete (I) grade and must take a make-up exam during "
        "the first two weeks of the following semester."
    ),
    "06_graduation_requirements.txt": (
        "Undergraduate Graduation Requirements\n"
        "To graduate with a Bachelor's degree in Computer Science and AI, a student must:\n"
        "1. Complete at least 132 credit hours including all core and elective requirements.\n"
        "2. Maintain a minimum cumulative GPA of 2.0.\n"
        "3. Successfully pass the Senior Graduation Project (6 credits) and complete summer training."
    ),
    "07_prerequisites_policy.txt": (
        "Course Prerequisites Policy\n"
        "Students cannot register for a course unless they have passed all of its listed prerequisites.\n"
        "In exceptional cases for graduating seniors only, the Department Chair may approve taking a "
        "prerequisite concurrently (co-requisite) if the student has a GPA of 2.5 or higher."
    ),
    "08_course_withdrawal.txt": (
        "Course Withdrawal (W Grade) Policy\n"
        "After the add/drop period, students may withdraw from a course up until the end of Week 10.\n"
        "A withdrawn course receives a 'W' grade on the transcript, which does not affect the GPA.\n"
        "Students cannot withdraw if doing so drops their load below the minimum of 9 credit hours."
    ),
    "09_academic_advising.txt": (
        "Academic Advising Guidelines\n"
        "Every student is assigned an academic advisor to help plan their semester schedule, "
        "check prerequisites, and resolve registration issues.\n"
        "Students should book an advising slot in advance during registration weeks and bring "
        "their current transcript and proposed course list."
    ),
    "10_academic_integrity.txt": (
        "Academic Integrity and Plagiarism Policy\n"
        "All submitted assignments, code, and projects must be the student's own work.\n"
        "Copying from other teams or submitting code you cannot explain during the oral defense "
        "results in a zero for the assignment or project.\n"
        "Using AI assistants is permitted only when declared and when the student fully understands the work."
    ),
}


def ensure_policy_files() -> None:
    """Create the 10 university policy .txt files if they do not exist yet."""
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLE_POLICIES.items():
        file_path = POLICIES_DIR / filename
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")


def clean_text(text: str) -> str:
    """Normalize whitespace and strip stray blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def get_vectorstore() -> Chroma:
    """Build or load the persistent Chroma vector database."""
    ensure_policy_files()
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)

    if CHROMA_DIR.exists() and any(CHROMA_DIR.iterdir()):
        return Chroma(persist_directory=str(CHROMA_DIR), embedding_function=embeddings)

    # 1. Load & clean documents
    docs = []
    for txt_file in sorted(POLICIES_DIR.glob("*.txt")):
        raw_text = txt_file.read_text(encoding="utf-8")
        cleaned = clean_text(raw_text)
        docs.append(Document(page_content=cleaned, metadata={"source": txt_file.name}))

    # 2. Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    # 3. Embed & store in ChromaDB
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(CHROMA_DIR),
    )


_vectorstore = None


def _get_cached_store() -> Chroma:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore()
    return _vectorstore


class PolicySearchInput(BaseModel):
    query: str = Field(..., min_length=3, description="The university policy question to search for")


@tool("search_university_policies", args_schema=PolicySearchInput)
def search_university_policies(query: str) -> str:
    """Search official university policy documents (attendance, grading, add/drop, probation, graduation, etc.) and return relevant excerpts with their source filenames."""
    try:
        store = _get_cached_store()
        results = store.similarity_search(query, k=TOP_K)
        if not results:
            return "No relevant university policy found for this query."

        formatted = []
        for idx, doc in enumerate(results, start=1):
            source = doc.metadata.get("source", "unknown")
            formatted.append(f"[{idx}] Source: {source}\n{doc.page_content}")
        return "\n\n".join(formatted)
    except Exception as e:
        return f"Error searching university policies: {e}"


# Quick standalone test
if __name__ == "__main__":
    print("Building/loading ChromaDB and testing RAG retrieval...")
    output = search_university_policies.invoke({"query": "What happens if I miss more than 25% of classes?"})
    print("\n--- Retrieved Chunks ---")
    print(output)
