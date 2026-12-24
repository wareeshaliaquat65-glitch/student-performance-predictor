"""Simple support rules written by us. They are not learned by the model."""
from common import pass_mark

MARGIN = 1  # within this many points of the pass mark counts as borderline


def is_borderline(pred):
    return abs(pred - pass_mark()) <= MARGIN


def suggestions(student):
    actions = []
    if student["grade_2"] < pass_mark():
        actions.append("Extra classes or revision sessions")
    if student["grade_2"] <= student["grade_1"] - 2:
        actions.append("Ask why the grade dropped")
    if student["absences"] >= 10:
        actions.append("Follow up on attendance")
    if student["failures"] >= 1:
        actions.append("Support in previously failed subjects")
    if student["study_time"] == 1:
        actions.append("Help make a study plan")
    if student["higher_education"] == 0:
        actions.append("Talk about future goals")
    return actions or ["Regular check-ins"]