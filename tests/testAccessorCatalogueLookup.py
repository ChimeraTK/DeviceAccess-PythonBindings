#!/usr/bin/env python3
# SPDX-FileCopyrightText: Deutsches Elektronen-Synchrotron DESY, MSK, ChimeraTK Project <chimeratk-support@desy.de>
# SPDX-License-Identifier: LGPL-3.0-or-later

import os
import sys
import unittest
import numpy as np

# fmt: off
# This is a hack for now. What this does is, add the build directory to python's
# path, so that it can find the deviceaccess module. Formatting is switched off,
# so the import is not sorted into the others.
sys.path.insert(0, os.path.abspath(os.path.join(os.curdir, "..")))
import deviceaccess as da
# fmt: on

#####################################################################################################################


class TestAccessorCatalogueLookup(unittest.TestCase):

    def setUp(self):
        self.dev = da.Device("(dummy:bitRange?map=./deviceInformation/bitRange.jmap)")
        self.dev.open()

    def tearDown(self):
        self.dev.close()

    def testScalarAccessorNameDiffersFromCatalogueKey(self):
        acc = self.dev.getScalarRegisterAccessor(np.int32, "SCALAR_BITS", accessModeFlags=[da.AccessMode.raw])

        self.assertNotEqual(acc.getName(), "SCALAR_BITS")
        self.assertTrue(acc.getName().startswith("/#/"))

        parent = self.dev.getScalarRegisterAccessor(np.int32, "SCALAR_PARENT", accessModeFlags=[da.AccessMode.raw])
        parent.set(0x1800)
        parent.write()

        acc.read()
        self.assertEqual(acc.getAsCooked(), 1.5)

    def testOneDAccessorNameDiffersFromCatalogueKey(self):
        acc = self.dev.getOneDRegisterAccessor(np.int32, "ONE_D_BITS", accessModeFlags=[da.AccessMode.raw])

        self.assertNotEqual(acc.getName(), "ONE_D_BITS")
        self.assertTrue(acc.getName().startswith("/#/"))

        parent = self.dev.getOneDRegisterAccessor(
            np.int32, "ONE_D_PARENT", accessModeFlags=[da.AccessMode.raw])
        parent.set([0x1800, 0x2800])
        parent.write()

        acc.read()
        self.assertEqual(acc.getAsCooked(0), 1.5)
        self.assertEqual(acc.getAsCooked(1), 2.5)


if __name__ == "__main__":
    unittest.main()
