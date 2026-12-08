"""Reviewed bilingual presentations for exact frozen visa annotations."""

from hashlib import sha256

from rag.index import canonical

# The digest binds each presentation to its legal basis, not just a record ID
# or a mention of an annex. A changed annotation requires separate review.
RULES = {
    "fra-selected-visa-required": (
        "33c1a5367294da4f6b7adf4a8f8658e6212e82351b1bab49d7676349bf8b9495", "visa_required", "schengen", None),
    "prt-selected-visa-required": (
        "05028175075e4d1a0f66e5309c8f1ab585b57fb3e1283b4018b5a60f1fc6f9b0", "visa_required", "schengen", None),
    "kgz-annex1-selected-visa-free": (
        "c90f9fed54e01d27637bebcbf5c774e60b60394a764c742c55def9781f338ced", "visa_not_required", "kgz", 30),
    "kgz-fra-tourist-stay": (
        "1c313ce9c22ea6c4813b1ecf2a66c696fe49735f94dba8448fd4fae1fb3a6045", "visa_not_required", "kgz_fra", 30),
    "tha-exempt-selected-30d": (
        "be84e0c8ca5f998f9f5809fc338db80e3581a6ced6a0104b4f599304c940f28e", "visa_not_required", "tha", 30),
    "tha-uzb-previsa": (
        "2f4b75bfc2bb2f6b6f3c6bea56c61ce07d1e6f05ea35516b84859815bfe997f0", "visa_required", "tha_uzb", None),
    "tur-tourism-visa-exemptions": (
        "9c09047f3adf92c30f12d7cc8625b7aba761a9eaadc3c4b064d8e7e4178773db", "visa_not_required", "tur", 90),
    "tur-short-stay-global-cap": (None, "visa_not_required", "tur", 90),
    "tur-india-conditional-evisa": (
        "a11a47289d3faec7eacec5f7c6d6a2fe8d8f09c51bfed813574cfdd01792d558", "conditional", "tur_ind", None),
}

# Cloud decisions bind the complete independently reviewed record, including
# source, temporal scope and exceptions, not the academic excerpt digest.
CLOUD_RULE_HASHES = {
    "fra-selected-visa-required": "78344c5110b112e53a56a2fccf63c045671cfd202897b8885a617dde82cf7716",
    "prt-selected-visa-required": "54c8612c1ad6ca0dd280b410a9996797bf7fdebc551d2afd486e12df1a64d7e7",
    "kgz-fra-tourist-stay": "dbe83a8f506786710faa0ac04276b1eda40b8ef9e90134f90cf57153f6d5a271",
    "tur-tourism-visa-exemptions": "e43c5ae11c06f060d7d56905f2032afd61c6d4152995f59d7e271db267ba78f7",
    "tur-india-conditional-evisa": "c5ca50355a915289b7b9d401c8adda9932cc8039c1b67b7c882b3e19d643a4a3",
    "tha-uzb-previsa": "f12e846737233c9005252a3ad5ed3257a2a3657c449cfae78dfbb9c7faf5a7c8",
    "tha-exempt-selected-30d": "c285d09553bcf2754273291a05c5c76ea67fa84ee8b04e7ce73ad8973212c5d4",
    "tur-short-stay-global-cap": "08fb7c34de791c96445e98d16d80aca4b6cc77ac788f9767936af20f667c61a5",
}

DETAILS = {
    "schengen": (
        "Article 3 sets the visa rule for crossing the Schengen external border. Annex I is the list of citizenships it covers. An already valid recognized visa may meet the requirement; residence or free-movement rights can change which rule applies.",
        "Статья 3 устанавливает визовое требование при пересечении внешней границы Шенгенской зоны. В Приложении I перечислены гражданства, на которые распространяется это правило. Уже имеющаяся действующая признанная виза может удовлетворять требованию; право на проживание или свободное передвижение может изменить применимое правило."),
    "kgz": (
        "Clause 13 allows a total of 30 visa-free days in each 60-day period from entry, unless an applicable treaty provides otherwise. Previous visits count; this is not an exemption from registration.",
        "Пункт 13 разрешает в общей сложности 30 безвизовых дней за каждый 60-дневный период со дня въезда, если применимый договор не предусматривает иное. Предыдущие поездки учитываются; это не освобождение от регистрации."),
    "kgz_fra": (
        "French travel advice describes visa-free visits up to 30 days. After a 30-day stay, wait 30 days before another visa-free visit.",
        "Рекомендации МИД Франции описывают безвизовые поездки до 30 дней. После 30-дневного пребывания нужно подождать 30 дней до следующей безвизовой поездки."),
    "tha": (
        "The exemption covers tourist stays of up to 30 days. Other entry conditions and the stay granted by immigration still apply.",
        "Безвизовый режим распространяется на туристические поездки до 30 дней. Другие условия въезда и срок, разрешённый пограничной службой, остаются в силе."),
    "tha_uzb": (
        "Obtain the appropriate Thai visa before travel. Neither the previous visa exemption nor visa on arrival applies under the cited rule.",
        "Получите соответствующую тайскую визу до поездки. По указанному правилу ни прежний безвизовый режим, ни виза по прибытии не применяются."),
    "tur": (
        "The exemption covers visits up to 90 days, subject to the general 90-in-180-day limit and previous visits.",
        "Безвизовый режим распространяется на поездки до 90 дней с учётом общего ограничения 90 дней за 180 дней и предыдущих поездок."),
    "tur_ind": (
        "A visa is required. A valid visa or residence permit from a Schengen member, the US, the UK or Ireland may qualify the traveler for a single-entry e-Visa for one month, subject to further conditions. A supporting document alone is not enough.",
        "Виза требуется. Действующая виза или вид на жительство страны Шенгенской зоны, США, Великобритании или Ирландии может дать право на однократную электронную визу на один месяц при соблюдении дополнительных условий. Одного подтверждающего документа недостаточно."),
}


def reviewed_rule(record, citizenship, *, profile="academic"):
    rule = RULES.get(record["id"])
    scope = record["scope"]
    if not rule or scope["citizenship_mode"] != "listed" or citizenship not in scope["citizenships"]:
        return None
    if profile == "cloud":
        expected = CLOUD_RULE_HASHES.get(record["id"])
        return rule if sha256(canonical(record).encode()).hexdigest() == expected else None
    return rule if profile == "academic" and sha256(record["content"]["text"].encode()).hexdigest() == rule[0] else None


def present(rule, request, *, last_known):
    _, outcome, detail, max_days = rule
    ru = request.language == "ru"
    heading = {
        "visa_required": ("Visa required for this ordinary-passport tourist profile.", "Для этого туристического профиля с обычным паспортом виза требуется."),
        "visa_not_required": ("Visa not required for a qualifying short tourist stay with an ordinary passport.", "Для короткой туристической поездки с обычным паспортом виза не нужна при соблюдении условий."),
        "conditional": ("Conditional visa route for this ordinary-passport tourist profile.", "Для этого туристического профиля с обычным паспортом способ получения визы зависит от условий."),
    }
    intro = heading[outcome][ru]
    interval = (request.end_date - request.start_date).days if request.end_date and request.start_date else 0
    if max_days and (interval >= max_days or (request.duration_days or 0) > max_days):
        outcome = "conditional"
        intro = ("The cited exemption has a stay limit; the dates alone do not establish that this trip qualifies.",
                 "У безвизового режима есть ограничение по сроку пребывания; по одним датам нельзя подтвердить, что поездка соответствует условиям.")[ru]
    prefix = ("Under the last-verified rule: ", "По последнему проверенному правилу: ")[ru] if last_known else ""
    return outcome, f"{prefix}{intro} {DETAILS[detail][ru]}"
