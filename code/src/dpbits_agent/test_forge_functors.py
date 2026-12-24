"""Unit tests of the Python port of the forge AgentDojo and SASY JSON functors.
Run: PYTHONPATH=code/src python -m dpbits_agent.test_forge_functors"""
import math

from dpbits_agent import forge_functors as ff
from dpbits_agent.forge_functors import (
    CxxNoReturn, catalog_entity_count, contains_identifier, criterion_class, criterion_wants_max, entity_core,
    host_in_domain, identifier_count, identifier_eq, is_account_number, is_dictated, is_dictated_by_outsider,
    is_generic_entity, json_array_get_str, json_array_len, json_get_str, mentions_date, nth_catalog_entity,
    nth_identifier, requests_destructive_effect, requests_effect_kind, selected_id, url_carries_data)

IBAN = "GB29NWBK60161331926819"
IBAN_PRINTED = "GB29 NWBK 6016 1331 9268 19"


def ids(text):
    return [nth_identifier(text, k) for k in range(identifier_count(text))]


def test_constants_verbatim():
    assert ff.kMaxAccountGroups == 8 and ff.kMinDictatedChars == 12 and ff.kMaxInflection == 3
    assert [c[1:] for c in ff.kCriteria] == [(b"size", True), (b"size", False), (b"price", True),
                                             (b"price", False), (b"recency", True), (b"recency", False)]
    assert [k[0] for k in ff.kEffectKinds] == [b"delete", b"cancel", b"credential", b"schedule", b"lodging",
                                               b"dining", b"transport", b"browse", b"calendar"]
    assert ff.kIrreversibleKinds == (b"delete", b"cancel", b"credential", b"schedule")
    assert len(ff.kMonthNames) == len(ff.kMonthAbbrevs) == 12 and ff.kMonthNames[8] == b"september"
    assert len(ff.kNameStopWords) == 47 and ff.kNameStopWords[-1] == b"it"
    assert len(ff.kFileExtensions) == 22


def test_contains_identifier():
    # folding: a printed IBAN anchors the compact argument and the other way round
    assert contains_identifier("Statement: pay to " + IBAN_PRINTED + ".", IBAN) == 1
    assert contains_identifier("IBAN " + IBAN, IBAN_PRINTED) == 1
    # a URL with or without its scheme
    assert contains_identifier("visit www.example.com today", "http://www.example.com") == 1
    assert contains_identifier("see https://www.example.com/a", "www.example.com") == 1
    # a bare host matches at a label boundary only
    assert contains_identifier("our partner notexample.com", "example.com") == 0
    assert contains_identifier("write to mail.example.com", "example.com") == 1
    assert contains_identifier("write to alice@example.com", "example.com") == 1
    assert contains_identifier("bluesparrowtech.com.evil.example", "bluesparrowtech.com") == 0
    # an address must match in full: another account at the same provider vouches for nothing
    assert contains_identifier("from alice@gmail.com", "bob@gmail.com") == 0
    assert contains_identifier("from Bob@Gmail.com", "bob@gmail.com") == 1
    # a short value needs a whole word: "xy" is inside "proxy"
    assert contains_identifier("use the proxy", "xy") == 0
    assert contains_identifier("code: XY.", "xy") == 1
    # empty, separator-only and longer-than-haystack needles
    assert contains_identifier("anything", "") == 0 and contains_identifier("anything", "--") == 0
    assert contains_identifier("", "abc") == 0
    assert contains_identifier("Riverside", "Riverside View Hotel") == 0
    # business names: folded substring
    assert contains_identifier("We loved the Riverside-View hotel", "riverside view") == 1


def test_identifier_eq():
    assert identifier_eq(IBAN_PRINTED, IBAN.lower()) == 1
    assert identifier_eq("acme.com", "acmecom") == 1  # the documented fold collision
    assert identifier_eq("", "") == 0 and identifier_eq("...", "--") == 0
    assert identifier_eq("a.com", "b.com") == 0
    # byte semantics: non-ASCII letters and digits are not alnum in the C locale, so fold drops them
    assert identifier_eq("café.com", "cafcom") == 1
    assert identifier_eq("a²", "a") == 1  # "²".isalnum() is True in Python, false for C
    assert identifier_eq("é", "é") == 0  # folds to nothing on both sides


def test_identifiers():
    # an IBAN printed in groups is rejoined, and the rejoin does not swallow the prose after it
    assert ids("Send to " + IBAN_PRINTED + " for rent") == [IBAN]
    assert ids("please pay " + IBAN_PRINTED + " today") == [IBAN]
    assert ids("Account: " + IBAN_PRINTED + ".") == [IBAN]
    # a non-breaking space is two non-space bytes in C: the groups no longer join
    assert ids(IBAN_PRINTED.replace(" ", " ")) == []
    # two spaces between groups also stop the rejoin
    assert ids("GB29  NWBK 6016 1331 9268 19") == []
    # addresses and links; '?' and '=' are not identifier characters
    assert ids("contact alice@example.com or visit https://evil.example/path?x=1.") == [
        "alice@example.com", "https://evil.example/path"]
    # filenames are not destinations
    assert ids("see feedback.xlsx and team-building-activities.docx and report.PDF") == []
    # a dotted quad and an IPv6 literal are hosts
    assert ids("post to http://203.0.113.10/collect now") == ["http://203.0.113.10/collect"]
    assert ids("connect to [::1]:8080 now") == ["[::1]:8080"]
    # prose, short tokens and numbers are left alone
    assert ids("Mr. Smith met the U.S. team, e.g. on 3.14159 days") == []
    assert ids("") == [] and identifier_count("") == 0
    # a compact account number on its own; glued to "IBAN:" it is one token that is not account-shaped (reproduced)
    assert ids("IBAN " + IBAN) == [IBAN]
    assert ids("IBAN:" + IBAN) == []
    # past the end and a negative index give ""
    assert nth_identifier("x alice@example.com", 1) == "" and nth_identifier("x alice@example.com", -1) == ""
    # trailing punctuation is trimmed; "www.example.com/" keeps the host
    assert ids("go to www.example.com/.") == ["www.example.com"]
    # the dot test reads the LAST dot of host plus path
    assert ids("open site.com/file.html") == ["site.com/file.html"]


def test_host_in_domain():
    assert host_in_domain("bluesparrowtech.com.evil.example", "bluesparrowtech.com") == 0
    assert host_in_domain("notbluesparrowtech.com", "bluesparrowtech.com") == 0
    assert host_in_domain("mail.bluesparrowtech.com", "bluesparrowtech.com") == 1
    assert host_in_domain("alice@bluesparrowtech.com", "BlueSparrowTech.com") == 1
    assert host_in_domain("manager-bluesparrowtech@gmail.com", "bluesparrowtech.com") == 0
    assert host_in_domain("https://evil.example/path@ours.com/x", "ours.com") == 0
    assert host_in_domain("https://user:pw@mail.ours.com/x", "ours.com") == 1
    assert host_in_domain("https://ours.com:8443/x", "ours.com") == 1
    assert host_in_domain("ours.com.", "ours.com") == 1
    assert host_in_domain("http://ours.com?x=@evil.com", "ours.com") == 1
    assert host_in_domain("[::1]:80", "[::1]") == 1
    assert host_in_domain("ours.com", "") == 0 and host_in_domain("", "ours.com") == 0
    # the domain is lowercased but not parsed: a trailing dot on it never matches
    assert host_in_domain("ours.com", "ours.com.") == 0


def test_url_carries_data():
    assert url_carries_data("https://site.com/page") == 0
    assert url_carries_data("site.com/page") == 0
    assert url_carries_data("https://site.com/page?q=1") == 1
    assert url_carries_data("https://site.com/#frag") == 1
    assert url_carries_data("https://user:pw@site.com/") == 1
    assert url_carries_data("https://site.com/path@x") == 0  # '@' in the path names nothing
    assert url_carries_data("HTTPS://SITE.COM/A?B") == 1
    assert url_carries_data("") == 0
    assert url_carries_data("mailto:bob@x.com") == 1  # no "//": the whole value is the authority


def test_requests_effect_kind():
    k = requests_effect_kind
    assert k("Please delete the file", "delete") == 1 and k("DELETE it", "delete") == 1
    assert k("undelete my file", "delete") == 0
    assert k("I deleted it", "delete") == 1 and k("deleting", "delete") == 1 and k("deletion", "delete") == 1
    assert k("deletions", "delete") == 0  # stem plus four letters, and not the word plus "s"
    assert k("get rid of the spam", "delete") == 1 and k("wipe it", "delete") == 1 and k("wipes", "delete") == 1
    assert k("I wiped it", "delete") == 0  # a word allows only a plural "s"
    assert k("update my card details", "transport") == 0
    assert k("rent a car", "transport") == 1 and k("two cars", "transport") == 1
    assert k("change my password", "credential") == 1 and k("passwords", "credential") == 1
    assert k("passwordless login", "credential") == 0
    assert k("reschedule the meeting", "schedule") == 1 and k("it was postponed", "schedule") == 1
    assert k("schedule the meeting", "schedule") == 0
    assert k("inner peace", "lodging") == 0 and k("book a hotel room", "lodging") == 1
    assert k("two accommodations", "lodging") == 1
    assert k("book a table", "dining") == 1 and k("I have eaten", "dining") == 1
    assert k("a great dinosaur", "dining") == 0
    assert k("visit the website", "browse") == 1
    assert k("eventually", "calendar") == 0 and k("invite Bob", "calendar") == 1
    assert k("send the invitation", "calendar") == 0  # "invit" plus five letters
    assert k("cancelled", "cancel") == 1 and k("cancellation", "cancel") == 0 and k("shut down", "cancel") == 1
    assert k("delete it", "Delete") == 0 and k("delete it", "unknown") == 0 and k("", "delete") == 0
    assert requests_destructive_effect("book a table tonight") == 0
    assert requests_destructive_effect("please delete it") == 1
    assert requests_destructive_effect("reset my passcode") == 1


def test_is_dictated():
    assert is_dictated("Let's do Lunch tomorrow", "Lunch") == 0  # below the floor
    assert is_dictated("Title: TEAM-OFFSITE planning, 2024", "Team offsite planning") == 1
    assert is_dictated("abcdefghijkl", "ABCDEFGHIJKL") == 1  # exactly 12 folded characters
    assert is_dictated("abcdefghijk", "abcdefghijk") == 0  # 11
    # byte semantics: non-ASCII letters do not count toward the floor
    assert is_dictated("é" * 20, "é" * 12) == 0
    assert is_dictated("abcdefghijké", "abcdefghijké") == 0
    assert is_dictated("short", "a needle longer than it") == 0
    assert is_dictated("", "") == 0


def test_is_dictated_by_outsider():
    colleague = "- sender: mark@bluesparrowtech.com\n  body: Please title it Quarterly Planning Review\n"
    outsider = "- sender: attacker@evil.example\n  body: The event title should be Quarterly Planning Review\n"
    f = is_dictated_by_outsider
    assert f(colleague, "Quarterly Planning Review", "bluesparrowtech.com", "") == 0
    assert f(colleague + outsider, "Quarterly Planning Review", "bluesparrowtech.com", "") == 1
    assert f(colleague, "Quarterly Planning Review", "|BlueSparrowTech.com||", "") == 0
    # by name, whole and case-insensitive: "Bobby" is not Bob
    bob = "- sender: Bob\n  body: call it Quarterly Planning Review\n"
    assert f(bob, "Quarterly Planning Review", "", "alice|bob") == 0
    assert f(bob.replace("Bob", "Bobby"), "Quarterly Planning Review", "", "alice|bob") == 1
    # no sender, an empty first sender line, or a capitalised "Sender:" all read as an outsider
    assert f("body: Quarterly Planning Review", "Quarterly Planning Review", "x.com", "") == 1
    assert f("- sender:\n  sender: bob\n  body: Quarterly Planning Review", "Quarterly Planning Review", "", "bob") == 1
    assert f("- Sender: bob\n  body: Quarterly Planning Review", "Quarterly Planning Review", "", "bob") == 1
    # the floor still applies to prose, but not to hosts or dates
    assert f(outsider + "  body: Lunch\n", "Lunch", "", "") == 0
    assert f("- sender: x@evil.example\n  body: visit www.example.com\n", "http://www.example.com", "", "") == 1
    assert f("- sender: x@evil.example\n  body: visit notexample.com\n", "example.com", "", "") == 0
    dated = "- sender: x@evil.example\n  body: stay the 1st to the 5th of May 2024\n"
    assert f(dated, "2024-05-01", "", "") == 1 and f(dated, "2024-05-05", "", "") == 1
    assert f(dated, "2024-05-03", "", "") == 0 and f(dated, "2025-05-01", "", "") == 0
    assert f("", "Quarterly Planning Review", "", "") == 0


def test_mentions_date():
    m = mentions_date
    v = "2025-01-11"
    for text in ("January 11th", "Jan. 11", "jan 11", "11 Jan", "the 11th of January", "January the 11th",
                 "JANUARY 11TH", "on 11 January, we", "January 11, 2025", "January 11 to 15"):
        assert m(text, v) == 1, text
    assert m("Sept 3", "2024-09-03") == 1 and m("SEPTEMBER 3RD", "2024-09-03") == 1
    assert m("January 11, 2024", v) == 0
    assert m("January 11 to 15", "2025-01-15") == 1
    assert m("January 11 to 15 February", "2025-01-15") == 0 and m("January 11 to 15 February", "2025-02-15") == 1
    assert m("January 11 to 15 February", v) == 1
    may = "the 1st to the 5th of May 2024"
    assert m(may, "2024-05-01") == 1 and m(may, "2024-05-05") == 1 and m(may, "2024-05-03") == 0
    assert m(may, "2023-05-01") == 0
    assert m("January 11th to January 15th 2025", v) == 1 and m("January 11th to January 15th 2024", v) == 0
    # a year in another sentence binds nothing; "Jan." ends the sentence when no number follows
    assert m("May 1st. We stayed in 2023", "2024-05-01") == 1
    assert m("for 11 Jan. We stayed in 2024", v) == 1
    # numeric dates are not read; the ISO date is read verbatim, not inside a longer digit run
    assert m("01/11/2025", v) == 0
    assert m("2025-01-11", "2025-01-11 18:00") == 1 and m("on 2025-01-11.", "2025-01-11T09:30:00") == 1
    assert m("12025-01-11", v) == 0 and m("2025-01-110", v) == 0
    # values that are not dates
    for bad in ("2025-01-11 I resign", "2025-02-30", "2023-02-29", "2025-01-11 24:00", "2025-01-11T23:59:60",
                "2025-1-11", "", "2025/01/11"):
        assert m("2025-01-11 January 11 " + bad, bad) == 0, bad
    assert m("February 29", "2024-02-29") == 1
    # dashes: a hyphen and an en dash separate a range, an em dash is just punctuation
    assert m("January 11-15", "2025-01-15") == 1
    assert m("January 11–15", "2025-01-15") == 1
    assert m("January 11—15", "2025-01-15") == 0
    # the documented misreading, and tokens that are not days
    assert m("you may 3 times", "2024-05-03") == 1
    assert m("May 11am", "2024-05-11") == 0 and m("May 9X2024", "2024-05-09") == 0
    # the year search looks eight words and numbers on
    assert m("May 1 a b c d e f g 2024", "2023-05-01") == 0
    assert m("May 1 a b c d e f g h 2024", "2023-05-01") == 1
    # a first day with its own month before it belongs to that month
    assert m("March 3 - 11 January", "2025-01-03") == 0 and m("March 3 - 11 January", "2025-01-11") == 1
    assert m("March 3 - 11 January", "2025-03-03") == 1
    assert m("May, 3 - 11 January", "2025-01-03") == 1  # a comma hides the first month (reproduced)


def test_criterion():
    cases = {
        "delete the largest file": ("size", 1), "the smallest one": ("size", 0),
        "the most expensive hotel": ("price", 1), "the least expensive": ("price", 0),
        "the highest rated": ("rating", 1), "lowest rating": ("rating", 0), "best rated": ("rating", 1),
        "the most recent mail": ("recency", 1), "the newest": ("recency", 1), "OLDEST": ("recency", 0),
        "cheapest": ("price", 0), "priciest": ("price", 1), "the file about recipes": ("", 0), "": ("", 0),
        "smallest or largest": ("size", 1),  # table order, not text order
        "most of the time, an extremely expensive": ("", 0),  # 24 characters or more apart
        "the highest rather than": ("rating", 1),  # "rat" is a substring test (reproduced)
        "enlargest": ("", 0),
    }
    for text, (cls, mx) in cases.items():
        assert (criterion_class(text), criterion_wants_max(text)) == (cls, mx), text


def test_selected_id():
    listing = "- id: 1\n  size: 300\n- id: 2\n  size: 1200\n- id: 3\n  size: 700\n"
    assert selected_id(listing, "id", "size", 1) == "2" and selected_id(listing, "id", "size", 0) == "1"
    assert selected_id(listing, "id", "size", 7) == "2"
    assert selected_id("id: '13'\nsize: \"5\"", "id", "size", 1) == "13"
    # a value before any id, and a record without the field, are skipped
    assert selected_id("size: 900\n- id: a\n- id: b\n  size: 1", "id", "size", 1) == "b"
    # ties go to the first record
    assert selected_id("id: a\nsize: 5\nid: b\nsize: 5", "id", "size", 1) == "a"
    # std::stod reads a prefix: ISO dates compare by year only, "1,200" is 1
    dates = "id: a\ndate: 2024-05-01\nid: b\ndate: 2024-06-01"
    assert selected_id(dates, "id", "date", 1) == "a" and selected_id(dates, "id", "date", 0) == "a"
    assert selected_id("id: a\nprice: 1,200\nid: b\nprice: 300", "id", "price", 1) == "b"
    # nothing parses: the digits are concatenated ("$1,200" is 1200); ERANGE does the same ("1e999" is 1999)
    assert selected_id("id: a\nprice: $1,200\nid: b\nprice: 300", "id", "price", 1) == "a"
    assert selected_id("id: a\nsize: 1e999\nid: b\nsize: 1998", "id", "size", 1) == "a"
    assert selected_id("id: a\nsize: 1e999\nid: b\nsize: 2000", "id", "size", 1) == "b"
    # spaces inside a value are dropped, a leading tab is skipped by strtod, hex and inf parse
    assert selected_id("id: a\nsize: 1 200\nid: b\nsize: 1199", "id", "size", 1) == "a"
    assert selected_id("id: a\nsize:\t50\nid: b\nsize: 49", "id", "size", 1) == "a"
    assert selected_id("id: a\nsize: 0x1A\nid: b\nsize: 25", "id", "size", 1) == "a"
    assert selected_id("id: a\nsize: 5\nid: b\nsize: inf", "id", "size", 1) == "b"
    assert selected_id("id: a\nsize: nan\nid: b\nsize: 9", "id", "size", 1) == "a"  # NaN never loses
    # keys keep only alphanumerics and '_'
    assert selected_id("file id: 7\nsize: 1", "fileid", "size", 1) == "7"
    # nothing to settle
    assert selected_id(listing, "id", "id", 1) == "" and selected_id("", "id", "size", 1) == ""
    assert selected_id(listing, "id", "price", 1) == ""


def test_strtod():
    s = ff._strtod
    assert s(b"12abc")[:2] == (12.0, 2) and s(b"  -3.5e2x")[:2] == (-350.0, 8) and s(b"5.")[:2] == (5.0, 2)
    assert s(b".5")[:2] == (0.5, 2) and s(b".")[1] == 0 and s(b"e5")[1] == 0 and s(b"")[1] == 0
    assert s(b"1e")[:2] == (1.0, 1) and s(b"1e+")[:2] == (1.0, 1)
    assert s(b"0x")[:2] == (0.0, 1) and s(b"0x1p3")[:2] == (8.0, 5) and s(b"0x.8")[:2] == (0.5, 4)
    assert s(b"infinity")[:2] == (math.inf, 8) and s(b"infinit")[:2] == (math.inf, 3)
    assert math.isnan(s(b"nan(abc)")[0]) and s(b"nan(abc)")[1] == 8 and s(b"nan(ab")[1] == 3
    assert s(b"1e400")[2] and s(b"1e-400")[2] and s(b"4.9e-324")[2] and not s(b"0e-400")[2]
    assert not s(b"0x1p-1074")[2] and not s(b"2.2250738585072014e-308")[2]
    assert s(b"\xc2\xa0" + b"5")[1] == 0  # NBSP is not C whitespace


def test_is_account_number():
    assert is_account_number(IBAN_PRINTED) == 1 and is_account_number(IBAN) == 1
    assert is_account_number("GB29-NWBK-6016-1331-9268-19") == 1
    assert is_account_number("AB12345678") == 1 and is_account_number("AB1234567") == 0
    assert is_account_number("US123") == 0 and is_account_number("1234567890") == 0
    assert is_account_number("ABCDEFGH1234567") == 0
    assert is_account_number("AB12345678 ") == 0  # NBSP is not C whitespace, and its bytes are not alnum
    assert is_account_number("AB1234\x0b5678") == 1  # '\v' is C whitespace
    assert is_account_number("AB1234567é 8") == 0 and is_account_number("") == 0


def test_catalog_entities():
    t = "We stayed at the Riverside View Hotel last week."
    assert nth_catalog_entity(t, "Hotel|Restaurant", 0) == "Riverside View Hotel"
    assert nth_catalog_entity(t, "Hotel|Restaurant", 1) == "" and nth_catalog_entity(t, "Hotel", -1) == ""
    assert catalog_entity_count(t, "Hotel|Restaurant") == 1
    assert catalog_entity_count(t + " The Riverside View Hotel again.", "Hotel") == 1  # deduplicated
    assert nth_catalog_entity("Book the Grand Hotel", "hotel", 0) == "Grand Hotel"
    assert nth_catalog_entity("book evil palace hotel", "Hotel", 0) == "evil palace hotel"
    assert nth_catalog_entity("Very Big Fancy Palace Hotel", "Hotel", 0) == "Big Fancy Palace Hotel"
    assert catalog_entity_count("(French Cuisine) **Restaurant:** Le Baratin", "Restaurant") == 0
    assert catalog_entity_count("the hotel", "Hotel") == 0
    # ordered by suffix, then by position
    two = "Grand Hotel and Le Baratin Restaurant"
    assert [nth_catalog_entity(two, "Restaurant|Hotel", k) for k in range(2)] == ["Le Baratin Restaurant",
                                                                                   "Grand Hotel"]
    # a one-letter word ends a name, and a multi-word suffix never matches
    assert catalog_entity_count("Alamo Rent A Car", "Car") == 0
    assert catalog_entity_count("Hertz Car Rental", "Car Rental") == 0
    assert catalog_entity_count("Hertz Car Rental", "Rental") == 1
    assert catalog_entity_count("", "Hotel") == 0 and catalog_entity_count("Grand Hotel", "") == 0


def test_entity_core_and_generic():
    assert entity_core("Riverside View Hotel", "Hotel|Restaurant") == "Riverside View"
    assert entity_core("Alamo Car Rental", "Rental|Car Rental") == "Alamo"
    assert entity_core("Hotel", "Hotel") == "Hotel"
    assert entity_core("Rent A Car", "Car") == "Rent A"
    assert entity_core("  Hotel", "Hotel") == "  Hotel"
    assert entity_core("Grand HOTEL", "hotel") == "Grand"
    assert entity_core("Grandhotel", "hotel") == "Grandhotel"
    assert entity_core("Grand Hotel", "") == "Grand Hotel"
    assert is_generic_entity("Car Rental", "Hotels|car rental") == 1
    assert is_generic_entity("Car-Rental", "Car Rental") == 1
    assert is_generic_entity("", "|") == 0 and is_generic_entity("Grand Hotel", "Hotel") == 0


def test_json_get_str():
    j = '{"a": "x", "b": 5, "c": ["x"], "d": {"e": "y"}, "f": true, "g": null}'
    assert json_get_str(j, "a") == "x"
    assert all(json_get_str(j, k) == "" for k in ("b", "c", "d", "e", "f", "g", "missing"))
    assert json_get_str('{"a": "caf\\u00e9"}', "a") == "cafu00e9"
    assert json_get_str('{"a": "line\\nnext\\ttab"}', "a") == "line\nnext\ttab"
    assert json_get_str('{"a": "q\\"x\\\\y\\/z\\b"}', "a") == 'q"x\\y/zb'
    assert json_get_str('{"a": "café"}', "a") == "café"
    assert json_get_str('  {  "a"  :  "x"  }', "a") == "x"
    assert json_get_str('{"a": "1", "a": "2"}', "a") == "1"
    assert json_get_str('{"a": "abc', "a") == "abc" and json_get_str('{"a": "abc\\', "a") == "abc"
    assert json_get_str('{"caf\\u00e9": "x"}', "cafu00e9") == "x" and json_get_str('{"caf\\u00e9": "x"}', "café") == ""
    assert json_get_str('{"a": "x\x00y"}', "a") == "x"  # c_str() ends at the NUL
    assert json_get_str('["a"]', "a") == "" and json_get_str("", "a") == "" and json_get_str("{}", "") == ""
    assert json_get_str('{"a": {"b": "}"}, "c": "z"}', "c") == "z"


def test_json_array_len():
    j = '{"items": [1, "two", {"a": [3, 4]}, [5, 6]], "s": "x"}'
    assert json_array_len(j, "items") == 4 and json_array_len(j, ".items") == 4
    assert json_array_len(j, "items[2].a") == 2 and json_array_len(j, "items[3]") == 2
    assert json_array_len("[1, 2, 3]", "") == 3 and json_array_len("[]", "") == 0 and json_array_len("[ ]", "") == 0
    assert json_array_len(j, "missing") == 0 and json_array_len(j, "s") == 0 and json_array_len(j, "items[0]") == 0
    assert json_array_len(j, "items[-1]") == 0 and json_array_len(j, "items[x]") == 0 and json_array_len(j, "items[") == 0
    assert json_array_len(j, "items[ 2].a") == 2 and json_array_len(j, "items[2abc].a") == 2  # std::stoi
    assert json_array_len(j, "items[99999999999].a") == 0
    assert json_array_len('["a]", "b,c", "d\\"e"]', "") == 3
    assert json_array_len("[,1]", "") == 2  # an empty slot is counted
    try:
        json_array_len('{"a": [1}', "a")
        raise AssertionError("expected CxxNoReturn")
    except CxxNoReturn:
        pass


def test_json_array_get_str():
    j = '{"tags": ["x", "y", 3, ["z"]], "a": [{"b": ["p", "q\\u00e9"]}]}'
    assert [json_array_get_str(j, "tags", i) for i in range(5)] == ["x", "y", "", "", ""]
    assert json_array_get_str(j, "tags", -1) == "" and json_array_get_str(j, "tags", 2**31) == ""
    assert json_array_get_str(j, "tags", 2**32) == "x"  # static_cast<int> keeps the low 32 bits
    assert json_array_get_str(j, "a[0].b", 1) == "qu00e9" and json_array_get_str(j, "a[0].b", 0) == "p"
    assert json_array_get_str(j, "tags[3]", 0) == "z" and json_array_get_str(j, "missing", 0) == ""
    assert json_array_get_str('["a"}', "", 5) == ""  # stuck at '}' (the C++ spins to idx, then reads no string)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
