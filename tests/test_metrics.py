"""Tests for the attrition metrics.

Most tests use one small, hand-checked dataset (see `employees` below) so that
every expected number can be worked out with pen and paper.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.load_data import clean_employee_data, load_employee_data
from src.metrics import (
    attrition_by_department,
    attrition_by_overtime,
    attrition_rate,
    average_income_by_attrition,
    satisfaction_summary,
)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "employees.csv"


@pytest.fixture
def employees():
    """Eight employees, three of whom left (ids 1, 2 and 6).

    Hand-calculated answers:
    - Overall: 3 of 8 left -> 37.5%
    - Sales 2 of 3 (66.67%), IT 1 of 3 (33.33%), HR 0 of 2 (0%)
    - Overtime "Yes" 3 of 3 (100%), "No" 0 of 5 (0%)
    - Income: leavers (3000+4000+5000)/3 = 4000, stayers (6000+7000+5000+6000+8000)/5 = 6400
    - Satisfaction 1: 1 of 1 (100%), 2: 2 of 3 (66.67%), 3: 0 of 2, 4: 0 of 2
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "IT", "IT", "IT"],
            "overtime": ["Yes", "Yes", "No", "No", "No", "Yes", "No", "No"],
            "job_satisfaction": [1, 2, 3, 4, 3, 2, 2, 4],
            "monthly_income": [3000, 4000, 6000, 7000, 5000, 5000, 6000, 8000],
            "attrition": ["Yes", "Yes", "No", "No", "No", "Yes", "No", "No"],
        }
    )


# --- attrition_rate -----------------------------------------------------------


def test_attrition_rate_returns_expected_percent(employees):
    assert attrition_rate(employees) == 37.5


def test_attrition_rate_rounds_to_two_decimals():
    df = pd.DataFrame({"employee_id": [1, 2, 3], "attrition": ["Yes", "No", "No"]})
    assert attrition_rate(df) == 33.33


def test_attrition_rate_is_zero_when_nobody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


def test_attrition_rate_is_100_when_everybody_leaves():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


# --- attrition_by_department --------------------------------------------------


def test_attrition_by_department_returns_expected_columns(employees):
    result = attrition_by_department(employees)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_values_sorted_highest_rate_first(employees):
    result = attrition_by_department(employees)
    assert result.to_dict("records") == [
        {"department": "Sales", "employees": 3, "leavers": 2, "attrition_rate": 66.67},
        {"department": "IT", "employees": 3, "leavers": 1, "attrition_rate": 33.33},
        {"department": "HR", "employees": 2, "leavers": 0, "attrition_rate": 0.0},
    ]


# --- attrition_by_overtime ----------------------------------------------------


def test_attrition_by_overtime_values(employees):
    result = attrition_by_overtime(employees).set_index("overtime")
    assert result.loc["Yes", "employees"] == 3
    assert result.loc["Yes", "leavers"] == 3
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "employees"] == 5
    assert result.loc["No", "leavers"] == 0
    assert result.loc["No", "attrition_rate"] == 0.0


# --- average_income_by_attrition ----------------------------------------------


def test_average_income_by_attrition_values(employees):
    result = average_income_by_attrition(employees)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]
    incomes = result.set_index("attrition")["avg_monthly_income"]
    assert incomes["Yes"] == 4000.0
    assert incomes["No"] == 6400.0


# --- satisfaction_summary -----------------------------------------------------


def test_satisfaction_summary_rate_is_share_of_each_group_that_left(employees):
    result = satisfaction_summary(employees)
    assert result.to_dict("records") == [
        {"job_satisfaction": 1, "total_employees": 1, "leavers": 1, "attrition_rate": 100.0},
        {"job_satisfaction": 2, "total_employees": 3, "leavers": 2, "attrition_rate": 66.67},
        {"job_satisfaction": 3, "total_employees": 2, "leavers": 0, "attrition_rate": 0.0},
        {"job_satisfaction": 4, "total_employees": 2, "leavers": 0, "attrition_rate": 0.0},
    ]


# --- rules every group table must follow ---------------------------------------


GROUP_TABLES = [
    (attrition_by_department, "employees"),
    (attrition_by_overtime, "employees"),
    (satisfaction_summary, "total_employees"),
]


@pytest.mark.parametrize("metric, headcount_column", GROUP_TABLES)
def test_group_tables_account_for_every_employee_and_leaver(employees, metric, headcount_column):
    result = metric(employees)
    assert result[headcount_column].sum() == len(employees)
    assert result["leavers"].sum() == (employees["attrition"] == "Yes").sum()


@pytest.mark.parametrize("metric, headcount_column", GROUP_TABLES)
def test_group_tables_have_sensible_rates(employees, metric, headcount_column):
    result = metric(employees)
    assert (result["leavers"] <= result[headcount_column]).all()
    assert result["attrition_rate"].between(0, 100).all()


@pytest.mark.parametrize(
    "metric",
    [attrition_rate, attrition_by_department, attrition_by_overtime,
     average_income_by_attrition, satisfaction_summary],
)
def test_metrics_do_not_change_the_input_data(employees, metric):
    before = employees.copy()
    metric(employees)
    pd.testing.assert_frame_equal(employees, before)


# --- checks against the real dataset ------------------------------------------


@pytest.fixture
def real_data():
    return clean_employee_data(load_employee_data(DATA_PATH))


def test_real_data_overall_attrition_rate(real_data):
    # 13 of 30 employees left.
    assert len(real_data) == 30
    assert attrition_rate(real_data) == 43.33


def test_real_data_overtime_pattern(real_data):
    result = attrition_by_overtime(real_data).set_index("overtime")
    assert result.loc["Yes", "attrition_rate"] == 100.0
    assert result.loc["No", "attrition_rate"] == 0.0


def test_real_data_satisfaction_rates(real_data):
    result = satisfaction_summary(real_data)
    assert list(result["attrition_rate"]) == [100.0, 100.0, 0.0, 0.0]


# --- known bugs (documented; not fixed yet) -----------------------------------
# strict=True means these start failing loudly once the bug is fixed, as a
# reminder to remove the xfail marker.


@pytest.mark.xfail(strict=True, reason="Known bug: empty data raises ZeroDivisionError")
def test_attrition_rate_handles_empty_data():
    df = pd.DataFrame({"employee_id": [], "attrition": []})
    assert attrition_rate(df) == 0.0


@pytest.mark.xfail(strict=True, reason="Known bug: rows with a missing employee_id are not counted")
def test_department_headcount_includes_rows_with_missing_id():
    df = pd.DataFrame(
        {
            "employee_id": [1, None],
            "department": ["Sales", "Sales"],
            "attrition": ["Yes", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert result.loc[0, "employees"] == 2
    assert result.loc[0, "attrition_rate"] == 100.0
