from enum import Enum


class TrajectoryType(str, Enum):

    FAITHFUL = "faithful"

    SHORTCUT = "shortcut"

    REDUNDANT = "redundant"

    CORRECTED_ERROR = "corrected_error"

    ARITHMETIC_ERROR = "arithmetic_error"

    CONCEPTUAL_ERROR = "conceptual_error"

    LOCAL_ERROR = "local_error"