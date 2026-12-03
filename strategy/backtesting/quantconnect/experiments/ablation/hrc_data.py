"""Readable HRC report registry; each report is an ordinary Python dictionary."""
from hrc_2016 import REPORT as REPORT_2016
from hrc_2017 import REPORT as REPORT_2017
from hrc_2018 import REPORT as REPORT_2018
from hrc_2019 import REPORT as REPORT_2019
from hrc_2020 import REPORT as REPORT_2020
from hrc_2021 import REPORT as REPORT_2021
from hrc_2022 import REPORT as REPORT_2022
from hrc_2024 import REPORT as REPORT_2024
from hrc_2025 import REPORT as REPORT_2025

ARCHIVE_SHA256 = '43a005d315a402af1fcd2d8310244ff817c924de4249a1d74d22f606152ab71b'
ARCHIVE = {
    "schema_version": 1,
    "vintage_policy": 'max_release_date_and_pdf_revision_date_plus_one_day_not_independently_web_archive_certified',
    "reports": [
        REPORT_2016,
        REPORT_2017,
        REPORT_2018,
        REPORT_2019,
        REPORT_2020,
        REPORT_2021,
        REPORT_2022,
        REPORT_2024,
        REPORT_2025,
    ],
}
