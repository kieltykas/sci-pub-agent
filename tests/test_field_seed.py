import numpy as np

from src.classify.fields import agreement_at_margin, seed_field


def test_sharp_titles_land_in_the_teacher_order():
    assert seed_field("Leczenie pacjenta na oddziale chirurgii", "") == "medyczne"
    assert seed_field("Hodowla zwierząt gospodarskich", "zootechnika") == "rolnicze"
    assert seed_field("Microstructure and mechanical properties of steel", "") == "inzynieryjne"
    assert seed_field("Machine learning in computer science", "") == "scisle_przyrodnicze"
    assert seed_field("Historia filozofii nowożytnej", "teologia") == "humanistyczne"
    assert seed_field("Socjologia edukacji", "pedagogika") == "spoleczne"


def test_mixed_and_junk_do_not_teach():
    assert seed_field("Biofield energy treatment", "medycyna") is None
    assert seed_field("Machine learning in clinical patient treatment", "") is None
    assert seed_field("Wstęp", "") is None


def test_margin_cut_keeps_only_the_sure_slice():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    pred = np.array([0, 0, 1, 0, 1, 1])
    margin = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.6])
    cut, agreement = agreement_at_margin(y_true, pred, margin, target=0.9, min_count=3)
    assert agreement >= 0.9
    assert cut >= 0.6
