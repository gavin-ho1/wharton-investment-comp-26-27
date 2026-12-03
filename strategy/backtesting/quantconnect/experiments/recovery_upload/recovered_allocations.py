from recovered_1 import ROWS as R0
from recovered_2 import ROWS as R1
from recovered_3 import ROWS as R2
ARCHIVE = {'schema_version': 1,
 'source_run_id': '9e8e412dc82f23b2cdfb34092b4b78b6',
 'source_status': 'partial_dated_targets',
 'decision_dates': ['2016-10-31',
                    '2017-10-31',
                    '2018-10-31',
                    '2019-10-31',
                    '2020-10-30',
                    '2021-10-29',
                    '2022-10-31',
                    '2023-10-31',
                    '2024-10-31',
                    '2025-10-31']}
ARCHIVE['allocations'] = R0 + R1 + R2
PREFIX = {'archive': ARCHIVE, 'payload_sha256': '22f331ff06343a0868a341f106d4f1f3fd85f31c663c82becc7daabe83bc10cc'}
