from __future__ import annotations


class RetainProfitsPolicy:
    def distribute(self, wealths, profits):
        return wealths


class DistributeProfitsPolicy(RetainProfitsPolicy):
    pass


class WagePolicy(RetainProfitsPolicy):
    pass


class RentPolicy(RetainProfitsPolicy):
    pass


class TaxAndRedistributePolicy(RetainProfitsPolicy):
    pass
