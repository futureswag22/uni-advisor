import json
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import tool

DATA_FILE = Path(__file__).parent / "data" / "university.json"

GRADE_POINTS = {
    "A": 4.0, "A-": 3.7,
    "B+": 3.3, "B": 3.0, "B-": 2.7,
    "C+": 2.3, "C": 2.0, "C-": 1.7,
    "D+": 1.3, "D": 1.0,
    "F": 0.0,
}


def _load_db() -> dict:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Database file not found at {DATA_FILE}")
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_db(data: dict) -> None:
    with open(DATA_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# ---------- Tool 1: Calculate GPA ----------
class CourseGrade(BaseModel):
    grade: str = Field(..., description="Letter grade such as A, B+, C, F")
    credits: int = Field(..., gt=0, le=6, description="Credit hours (1 to 6)")


class CalculateGPAInput(BaseModel):
    courses: List[CourseGrade] = Field(..., min_length=1, description="List of courses with grade and credits")


@tool("calculate_gpa", args_schema=CalculateGPAInput)
def calculate_gpa(courses: List[CourseGrade]) -> str:
    """Calculate semester GPA from a list of letter grades and credit hours."""
    try:
        total_points = 0.0
        total_credits = 0
        for item in courses:
            grade_key = item.grade.strip().upper()
            if grade_key not in GRADE_POINTS:
                return f"Error: Invalid grade '{item.grade}'. Allowed grades: {', '.join(GRADE_POINTS.keys())}."
            total_points += GRADE_POINTS[grade_key] * item.credits
            total_credits += item.credits

        gpa = round(total_points / total_credits, 2)
        return f"Calculated GPA: {gpa} (Total Credits: {total_credits})"
    except Exception as e:
        return f"Error calculating GPA: {e}"


# ---------- Tool 2: Lookup Course & Advising Slots ----------
class LookupInput(BaseModel):
    course_code: Optional[str] = Field(None, description="Course code like CS201 or AIM414 (optional)")
    show_available_slots: bool = Field(False, description="Set true to list available advising slots")


@tool("lookup_course_and_slots", args_schema=LookupInput)
def lookup_course_and_slots(course_code: Optional[str] = None, show_available_slots: bool = False) -> str:
    """Look up course details (credits, prerequisites) or list available academic advising slots."""
    try:
        db = _load_db()
        results = []

        if course_code:
            code_upper = course_code.strip().upper()
            match = next((c for c in db["courses"] if c["code"].upper() == code_upper), None)
            if match:
                prereqs = ", ".join(match["prerequisites"]) if match["prerequisites"] else "None"
                results.append(
                    f"Course {match['code']} - {match['name']} | Credits: {match['credits']} | Prerequisites: {prereqs}"
                )
            else:
                results.append(f"Course '{course_code}' was not found in the catalog.")

        if show_available_slots:
            slots = [s for s in db["advising_slots"] if s["status"] == "available"]
            if slots:
                slot_lines = [
                    f"- {s['slot_id']}: {s['advisor']} on {s['day']} at {s['time']}"
                    for s in slots
                ]
                results.append("Available Advising Slots:\n" + "\n".join(slot_lines))
            else:
                results.append("No advising slots are currently available.")

        if not results:
            return "Please provide a course_code or set show_available_slots=True."

        return "\n\n".join(results)
    except Exception as e:
        return f"Error reading university database: {e}"


# ---------- Tool 3: Book Advising Slot (with Human Confirmation) ----------
class BookSlotInput(BaseModel):
    slot_id: str = Field(..., description="The advising slot ID to book, e.g., S1 or S2")
    student_name: str = Field(..., min_length=2, description="Full name of the student")


@tool("book_advising_slot", args_schema=BookSlotInput)
def book_advising_slot(slot_id: str, student_name: str) -> str:
    """Book an available academic advising slot. Requires human confirmation before saving."""
    try:
        db = _load_db()
        target_id = slot_id.strip().upper()
        slot = next((s for s in db["advising_slots"] if s["slot_id"].upper() == target_id), None)

        if not slot:
            return f"Error: Slot '{slot_id}' does not exist."
        if slot["status"] != "available":
            return f"Error: Slot '{target_id}' is already booked by {slot['booked_by']}."

        # Safety check: Human confirmation before modifying data
        print(f"\n[CONFIRMATION REQUIRED] Book slot {target_id} ({slot['advisor']}, {slot['day']} {slot['time']}) for '{student_name}'?")
        answer = input("Type 'y' to confirm or anything else to cancel: ").strip().lower()
        if answer != "y":
            return f"Booking cancelled by user for slot {target_id}."

        slot["status"] = "booked"
        slot["booked_by"] = student_name.strip()
        _save_db(db)
        return f"Success: Slot {target_id} with {slot['advisor']} ({slot['day']} at {slot['time']}) is now booked for {student_name}."
    except Exception as e:
        return f"Error booking slot: {e}"


# Quick standalone test
if __name__ == "__main__":
    print("--- Test 1: GPA ---")
    print(calculate_gpa.invoke({"courses": [{"grade": "A", "credits": 3}, {"grade": "B+", "credits": 3}]}))

    print("\n--- Test 2: Lookup ---")
    print(lookup_course_and_slots.invoke({"course_code": "AIM414", "show_available_slots": True}))

    print("\n--- Test 3: Booking (type 'n' to keep S1 free for later) ---")
    print(book_advising_slot.invoke({"slot_id": "S1", "student_name": "Youssef"}))
