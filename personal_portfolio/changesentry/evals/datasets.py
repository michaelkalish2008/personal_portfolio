"""Labelled eval data: customer messages by cause, and orders by expected route."""
from __future__ import annotations

import copy

from changesentry.presets import PRESETS_BY_ID

JEV_CASES = [
    # demand_change
    ("Our project slipped to Q3, please cut the order from 800 to 300 units.", "demand_change"),
    ("We need 200 more brackets than ordered, the new line opens early.", "demand_change"),
    ("Forecast dropped this month, reduce the quantity by half please.", "demand_change"),
    ("Can you increase the order to 1,500? Demand from our customers jumped.", "demand_change"),
    ("We only need 50 units now, the rest can come later in the year.", "demand_change"),
    ("Our client cancelled part of their project so we need fewer gearboxes.", "demand_change"),
    ("Please add another pallet, we are running low faster than expected.", "demand_change"),
    ("The site expansion is delayed, hold half of the quantity for now.", "demand_change"),
    ("Seasonal demand is lower than planned, we need 30% less.", "demand_change"),
    ("We are doubling production next month and need twice the seals.", "demand_change"),
    # pricing_terms
    ("The invoice does not show our agreed 10% discount.", "pricing_terms"),
    ("We expected 60-day payment terms, not 30. Please correct the invoice.", "pricing_terms"),
    ("Price on the confirmation is higher than our framework contract.", "pricing_terms"),
    ("We will not approve payment until the rebate is applied.", "pricing_terms"),
    ("Your new price list was not agreed with procurement.", "pricing_terms"),
    ("Please match the price from last quarter, the increase is not acceptable.", "pricing_terms"),
    ("The volume price should still apply even though we reduced the order.", "pricing_terms"),
    ("Freight cost was supposed to be included in the unit price.", "pricing_terms"),
    ("Our contract says payment on delivery, not prepayment.", "pricing_terms"),
    ("The cost per unit is wrong, it should be 4.10 not 4.60.", "pricing_terms"),
    # entry_error
    ("We ordered SN-4401, your confirmation shows SN-4410. Typo on your side.", "entry_error"),
    ("The quantity should be 100 cases, not 1,000. Looks like an extra zero.", "entry_error"),
    ("Wrong material number keyed in, we need the stainless version.", "entry_error"),
    ("Ship-to address on the order is incorrect, it should be our Antwerp site.", "entry_error"),
    ("The confirmation lists the wrong unit of measure, we ordered boxes not pieces.", "entry_error"),
    ("This must be a mistake, we never ordered the 2-inch fittings.", "entry_error"),
    ("Your rep entered our old customer number by mistake.", "entry_error"),
    ("We ordered blue seals; the order shows black. Please correct.", "entry_error"),
    ("Line 2 is duplicated on the confirmation, it should only appear once.", "entry_error"),
    ("Incorrect article keyed, should be VA-220 not VA-202.", "entry_error"),
    # supply_delivery
    ("We heard the plant is out of stock, when will this arrive?", "supply_delivery"),
    ("Delivery date moved by two weeks, that breaks our install schedule.", "supply_delivery"),
    ("Can you ship from the Rotterdam warehouse instead? The other plant is late.", "supply_delivery"),
    ("If the shipment cannot arrive by Friday we will cancel.", "supply_delivery"),
    ("Your carrier missed the pickup, please confirm a new delivery date.", "supply_delivery"),
    ("Stock shortage again on these bearings, please split the delivery.", "supply_delivery"),
    ("We need the goods earlier, can you pull the date forward a week?", "supply_delivery"),
    ("The plant change means a longer transit time, is that right?", "supply_delivery"),
    ("Backorder notice received, what is the new arrival date?", "supply_delivery"),
    ("Please hold delivery until our warehouse reopens next month.", "supply_delivery"),
]


def _variant(base_id: str, **changes) -> dict:
    p = copy.deepcopy(PRESETS_BY_ID[base_id])
    p["order"].update(changes)
    p["order"]["order_value"] = round(p["order"]["quantity"] * p["order"]["unit_price"], 2)
    return p


# (preset variant, expected band, expected terminal node)
ROUTING_CASES = [
    (_variant("clean"), "low", "auto_approve"),
    (_variant("clean", quantity=300), "low", "auto_approve"),
    (_variant("clean", region="Canada", material_group="Brackets", unit_price=15.0), "low", "auto_approve"),
    (_variant("clean", cust_writeoff_rate=0.004), "low", "auto_approve"),
    (_variant("clean", quantity=40, unit_price=95.0, material_group="Motors"), "low", "auto_approve"),
    (_variant("clean", change_type="incoterms", days_before_ship=8), "low", "auto_approve"),
    (_variant("clean", change_type="shipping_condition", days_before_ship=6), "low", "auto_approve"),
    (_variant("clean", change_type="route", days_before_ship=9), "low", "auto_approve"),
    (_variant("quantity_demand"), "high", "hold_and_escalate"),
    (_variant("quantity_demand", change_size_pct=0.8, days_before_ship=0), "high", "hold_and_escalate"),
    (_variant("quantity_demand", customer_id="C150", high_change_customer=0, cust_change_rate=0.2, cust_writeoff_rate=0.03), "high", "hold_and_escalate"),
    (_variant("quantity_demand", quantity=60, unit_price=4.5, material_group="Fasteners"), "high", "hold_and_escalate"),
    (_variant("price_dispute"), "medium", "draft_confirm"),
    (_variant("price_dispute", change_size_pct=0.3, days_before_ship=3), "medium", "draft_confirm"),
    (_variant("entry_error"), "medium", "draft_confirm"),
    (_variant("entry_error", region="US West"), "medium", "draft_confirm"),
    (_variant("entry_error", cust_writeoff_rate=0.015), "medium", "draft_confirm"),
    (_variant("delivery_issue"), "high", "hold_and_escalate"),
    (_variant("delivery_issue", cust_writeoff_rate=0.02, days_before_ship=6), "medium", "draft_confirm"),
    (_variant("clean", change_type="plant", days_before_ship=5), "low", "auto_approve"),
]
