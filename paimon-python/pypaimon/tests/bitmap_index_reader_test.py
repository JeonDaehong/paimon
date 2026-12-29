# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Bounded range reads for bitmap dictionary scans."""

import os
import tempfile
import unittest
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

from pypaimon.execution.python.globalindex.bitmap.bitmap_index_reader import BitmapIndexReader
from pypaimon.execution.python.globalindex.bitmap.bitmap_index_writer import BitmapIndexWriter
from pypaimon.execution.python.globalindex.key_serializer import create_serializer
from pypaimon.filesystem.local_file_io import LocalFileIO
from pypaimon.globalindex.global_index_meta import GlobalIndexIOMeta
from pypaimon.schema.data_types import AtomicType


class BitmapIndexReaderTest(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        serializer = create_serializer(AtomicType('INT'))
        file_io = LocalFileIO()
        writer = BitmapIndexWriter(file_io, directory.name, serializer)
        for row_id in range(5000):
            writer.write(row_id % 80, row_id)
        writer.write(None, 5000)
        entry = writer.finish()[0]
        size = os.path.getsize(os.path.join(directory.name, entry.file_name))
        self.reader = BitmapIndexReader(
            serializer, file_io, directory.name, GlobalIndexIOMeta(entry.file_name, size, entry.meta))
        self.addCleanup(self.reader.close)
        # Populate only dictionary metadata before counting bitmap reads.
        self.reader.visit_less_than(0)

    def test_equal_reads_only_the_selected_bitmap(self):
        with patch.object(self.reader, '_read_from', wraps=self.reader._read_from) as read:
            self.assertEqual(list(range(4, 5000, 80)), self.reader.visit_equal(4).results().to_list())
            self.assertEqual(1, read.call_count)
            self.assertEqual([], self.reader.visit_equal(80).results().to_list())
            self.assertEqual(1, read.call_count)

    def test_read_adjacent_bitmaps_once(self):
        for query, expected in [
            (lambda: self.reader.visit_between(2, 5), [i for i in range(5000) if 2 <= i % 80 <= 5]),
            (lambda: self.reader.visit_greater_or_equal(0), list(range(5000))),
            (lambda: self.reader.visit_less_than(5), [i for i in range(5000) if i % 80 < 5]),
        ]:
            with self.subTest(rows=len(expected)), patch.object(
                    self.reader, '_read_from', wraps=self.reader._read_from) as read:
                self.assertEqual(expected, query().results().to_list())
                self.assertEqual(1, read.call_count)

    def test_skip_gaps_and_limit_read_size(self):
        with patch.object(self.reader, '_read_from', wraps=self.reader._read_from) as read:
            rows = self.reader._scan_dictionary(lambda key: key in (0, 1, 4, 5))
            self.assertEqual([i for i in range(5000) if i % 80 in (0, 1, 4, 5)], rows.to_list())
            self.assertEqual(2, read.call_count)
            limit = read.call_args_list[0][0][1]
            read.reset_mock()
            with patch.object(self.reader, '_MAX_BITMAP_READ_BYTES', limit):
                rows = self.reader.visit_greater_or_equal(0).results()
                self.assertEqual(list(range(5000)), rows.to_list())
                self.assertGreater(read.call_count, 1)
                self.assertTrue(all(call[0][1] <= limit for call in read.call_args_list))

    def test_oversized_bitmaps_remain_individual_reads(self):
        with patch.object(self.reader, '_MAX_BITMAP_READ_BYTES', 1), patch.object(
                self.reader, '_read_from', wraps=self.reader._read_from) as read:
            rows = self.reader.visit_less_than(5).results()
            self.assertEqual([i for i in range(5000) if i % 80 < 5], rows.to_list())
            self.assertEqual(5, read.call_count)

    def test_short_read_fails_before_deserializing_postings(self):
        with patch.object(self.reader, '_read_from', return_value=b''):
            with self.assertRaisesRegex(EOFError, 'Truncated bitmap'):
                self.reader.visit_less_than(5)


class BitmapIndexKeyOrderTest(unittest.TestCase):

    KEYS = {
        'INT': [-65536, -256, -2, -1, 0, 1, 2, 255, 256, 257, 65536],
        'BIGINT': [-2 ** 40, -1, 0, 1, 255, 256, 2 ** 40],
        'DOUBLE': [-2.5, -1.0, -0.0, 0.0, 0.5, 1.0, 256.0],
        'DECIMAL(10, 2)': [Decimal('-2.56'), Decimal('-0.01'), Decimal('0.01'), Decimal('2.56')],
        'DECIMAL(20, 0)': [Decimal(-256), Decimal(-1), Decimal(0), Decimal(255), Decimal(256)],
        'TIMESTAMP(6)': [datetime(1969, 12, 31), datetime(1970, 1, 1, 0, 0, 0, 1),
                         datetime(1970, 1, 1, 0, 0, 0, 256), datetime(2026, 1, 1)],
        'STRING': ['a', 'ab', 'b', '\u00e9', '\U0001f600'],
    }

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def _open(self, data_type, keys, block_size, byte_order):
        serializer = create_serializer(AtomicType(data_type))
        writer = BitmapIndexWriter(LocalFileIO(), self.directory, serializer, block_size)
        if byte_order:
            # The order of files written before the keys were sorted by value.
            writer._sorted_bitmaps = lambda: sorted(writer._bitmaps.items())
        # Rows are not in key order.
        for row_id, key in reversed(list(enumerate(keys))):
            writer.write(key, row_id)
        entry = writer.finish()[0]
        size = os.path.getsize(os.path.join(self.directory, entry.file_name))
        reader = BitmapIndexReader(
            serializer, LocalFileIO(), self.directory,
            GlobalIndexIOMeta(entry.file_name, size, entry.meta))
        self.addCleanup(reader.close)
        return reader

    def test_find_keys_in_value_and_byte_order(self):
        for data_type, keys in self.KEYS.items():
            for block_size in (1, 32, 16 * 1024):
                for byte_order in (False, True):
                    with self.subTest(type=data_type, block_size=block_size, byte_order=byte_order):
                        reader = self._open(data_type, keys, block_size, byte_order)
                        for row_id, key in enumerate(keys):
                            self.assertEqual([row_id], reader.visit_equal(key).results().to_list())
                        self.assertEqual(
                            [0, len(keys) - 1],
                            reader.visit_in([keys[-1], keys[0]]).results().to_list())

                        reader = self._open(data_type, keys[::2], block_size, byte_order)
                        for key in keys[1::2]:
                            self.assertEqual([], reader.visit_equal(key).results().to_list())

    def test_write_keys_in_value_order(self):
        for data_type, keys in self.KEYS.items():
            with self.subTest(type=data_type):
                reader = self._open(data_type, keys, 1, False)
                serializer = create_serializer(AtomicType(data_type))
                self.assertEqual(
                    [serializer.serialize(key) for key in keys],
                    [block.first_key for block in reader._get_dictionary_blocks()])
