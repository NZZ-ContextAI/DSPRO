def test_lexicon_correct_fixes_rare_words_one_edit_away():
    from collections import Counter

    from ocr.postprocess import lexicon_correct

    lex = Counter({"Lotterien": 500, "Wiener": 1200, "sey": 13000, "fey": 450, "Börse": 300, "die": 9000,
                   "Lotterieu": 1, "Wieuer": 4})
    text, changes = lexicon_correct("Die Wieuer Lotterieu, die Bórse fey 28. um", lex)
    # "fey" occurs 450 times (a frequent OCR error, but could be a real word): known words stay
    assert text == "Die Wiener Lotterien, die Börse fey 28. um"
    assert ("Wieuer", "Wiener") in changes
    assert lexicon_correct("fey", lex, known=500)[0] == "sey"
    # a known capitalised word must not be "corrected" through its unknown lower-case form
    assert lexicon_correct("Kurs", Counter({"Kurs": 472, "kurz": 5000}))[0] == "Kurs"
    # the page's own OCR must not hint
    assert lexicon_correct("Wieuer", lex, exclude=Counter({"Wiener": 1200}))[0] == "Wieuer"
