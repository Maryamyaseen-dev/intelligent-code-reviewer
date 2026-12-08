"""Intentional buggy sample file for testing Project 4 Code Reviewer."""


def calculate_average(numbers):
    total = 0
    for n in numbers:
        total += n
    return total / len(numbers)


def normalize_name(name):
    try:
        return name.strip()
    except:
        return ""


def append_record(item, records=[]):
    cleaned = normalize_name(item)
    if cleaned != "":
        records.append(cleaned)
    return records
