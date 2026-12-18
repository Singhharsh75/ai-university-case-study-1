"""Generate the SYNTHETIC "Nimbus Edge" knowledge base in docs/knowledge_base/.

Purpose: a corpus whose documents are RELATED TO EACH OTHER through explicit identifiers, so the benefit of GraphRAG
(and the limits of keyword + vector search) can be demonstrated and tested:

  error codes      NXE-4102 ...        appear in manuals (error tables) and in many tickets
  article ids      KB-0207 ...         manuals and tickets point to wiki articles ("see KB-0207")
  ticket ids       TKT-3052 ...        tickets and articles point to tickets
  part numbers     PN-1220 ...         one part is described with different words in different documents

The manuals defer detailed repair procedures to the KB articles, and the articles deliberately do not repeat the error
codes, so a question that names only an error code cannot reach the article by keywords alone.

Deterministic. Everything is invented: products, codes, ids, names. No real customer data.

    python3 scripts/generate_graph_kb.py
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs" / "knowledge_base"
SEED = 20261218


def write(rel: str, doc_id: str, family: str, version: str, stype: str, product: str, body: str, ref_id: str = "") -> None:
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    front = (f"---\ndoc_id: {doc_id}\ndoc_family: {family}\nversion: {version}\nsource_type: {stype}\nproduct: {product}\n"
             f"access: public\nsynthetic: true\n" + (f"ref_id: {ref_id}\n" if ref_id else "") + "---\n")
    p.write_text(front + body.strip() + "\n")


def bullets(items): return [f"- {x}" for x in items]
def steps(items): return [f"{i}. {x}" for i, x in enumerate(items, 1)]


# =====================================================================================================================
# MANUALS (long, numbered sections so every citation can point at "section 8.1")
# =====================================================================================================================
def render_manual(m: dict) -> str:
    o = [m["intro"], ""]
    o += ["## 1 Overview", "### 1.1 Intended use", m["use"], "", "### 1.2 Package contents"] + bullets(m["box"]) + [""]
    o += ["## 2 Safety information", "### 2.1 General warnings"] + bullets([
        "Read this manual before installing or servicing the product.",
        "Installation and service must be done by trained personnel.",
        "Do not open the housing while the product is connected to mains or PoE power unless a procedure says so.",
        "Use only parts listed in section 9 or approved in a knowledge-base article."]) + [""]
    o += ["### 2.2 Electrical safety"] + bullets(m["electrical"]) + [""]
    o += ["### 2.3 Ventilation and operating environment"] + bullets(m["environment"]) + [""]
    o += ["## 3 Hardware description", "### 3.1 Ports and connectors"] + bullets(m["ports"]) + ["", "### 3.2 Status LEDs"] + bullets(m["leds"]) + [""]
    o += ["## 4 Installation", "### 4.1 Mounting"] + steps(m["mount"]) + ["", "### 4.2 First power-on"] + steps(m["poweron"]) + [""]
    o += ["## 5 Configuration"]
    for i, (title, lines) in enumerate(m["config"], 1):
        o += [f"### 5.{i} {title}"] + lines + [""]
    o += ["## 6 Maintenance"]
    for i, (title, lines) in enumerate(m["maintenance"], 1):
        o += [f"### 6.{i} {title}"] + lines + [""]
    o += ["## 7 Troubleshooting"]
    for i, (symptom, items) in enumerate(m["trouble"], 1):
        o += [f"### 7.{i} {symptom}"] + steps(items) + [""]
    o += ["## 8 Error codes", "Every error is written to the event log with its code and shown on the status page."]
    for i, (code, title, indicator, meaning, action) in enumerate(m["errors"], 1):
        o += [f"### 8.{i} {code} {title}", f"Indicator: {indicator}", f"Meaning: {meaning}", f"Action: {action}", ""]
    o += ["## 9 Spare parts and accessories"] + bullets([f"{pn}: {desc}. {note}" for pn, desc, note in m["parts"]]) + [""]
    o += ["## 10 Technical specifications"] + bullets([f"{k}: {v}" for k, v in m["specs"]]) + [""]
    o += ["## 11 Release history"] + bullets([f"{rel}: {text}" for rel, text in m["history"]]) + [""]
    o += ["## 12 Related articles"] + bullets(m["related"])
    return "\n".join(o)


NX100 = dict(
    family="nx100-edge-router-manual", version="3.2", product="NX-100 Edge Router",
    intro=("The Nimbus NX-100 is a dual-WAN edge router for branch offices and retail sites. This manual covers installation, "
           "configuration, maintenance, troubleshooting and the error codes reported by firmware 3.x. Detailed repair procedures "
           "are published as numbered knowledge-base articles (KB) and are referenced where they apply."),
    use=("The NX-100 terminates two internet uplinks, routes and firewalls traffic between them and up to four wired LAN segments, "
         "and is managed from the Nimbus cloud portal. It is intended for indoor installation in a cabinet or on a desk."),
    box=["NX-100 Edge Router", "12 V DC power adapter (PN-1101)", "Rack ears (PN-1330)", "RJ45 console cable (PN-1405)", "Quick start card"],
    electrical=["Use only the supplied 12 V adapter (PN-1101). The router draws 18 W typical and 26 W maximum.",
                "Disconnect the adapter before opening the housing."],
    environment=["Operating temperature 0 to 40 degrees C, humidity 10 to 90 percent non-condensing.",
                 "Keep 10 cm clear on the rear and both sides. Air flows from the front panel to the rear panel.",
                 "Do not install the unit in a closed cabinet without ventilation."],
    ports=["WAN1 and WAN2: 2.5 GbE RJ45", "LAN1 to LAN4: 1 GbE RJ45", "CONSOLE: RJ45 serial", "USB-C: service port", "RESET: recessed pinhole button", "DC IN: 12 V barrel connector"],
    leds=["Power: green solid = on, off = no power", "WAN1 / WAN2: green = link, amber = link without internet, off = no link",
          "Cloud: green = connected to the portal, blinking = connecting",
          "Status: green = normal, amber = warning, red blinking = fault (the blink count identifies the fault class)"],
    mount=["Attach the rack ears (PN-1330) or the rubber feet.", "Place the unit with the front panel facing the room.", "Leave the clearance given in section 2.3.", "Connect WAN1 to the primary modem."],
    poweron=["Connect the 12 V adapter to DC IN.", "Wait for the Power LED to turn green and the Cloud LED to start blinking.",
             "Open the Nimbus portal on a phone and choose Add device.", "Enter the claim code printed on the bottom label."],
    config=[
        ("Initial setup through the portal", ["Claim the device with the code on the label. The portal downloads the baseline configuration.", "The device reboots once and applies the configuration."]),
        ("WAN failover", ["WAN1 is primary and WAN2 is backup by default. Failover starts after 3 failed health checks at 5 second intervals.",
                          "To load-balance instead, choose Routing, then Dual WAN, then Balanced."]),
        ("Firewall zones", ["Three zones exist: LAN, GUEST and WAN. Traffic from WAN to LAN is blocked by default.", "Rules are evaluated top down; the first match wins."]),
        ("Firmware update", ["The portal offers an update when a newer release is available. The update takes about 4 minutes and reboots the unit once.",
                             "Do not remove power during an update. If an update fails, use the recovery procedure in KB-0644."]),
        ("Remote access", ["Remote administration is only available through the portal. Opening the web interface to the internet is not supported.", "Hardening guidance is in KB-0733."]),
    ],
    maintenance=[
        ("Cleaning", ["Wipe the housing with a dry cloth. Clean the front air inlet every 6 months with a soft brush.", "Environmental guidance is in KB-0840."]),
        ("Blower module", ["The blower module (PN-1220) is a wear part rated for 50,000 hours.",
                           "Replacement is a service procedure. The complete step-by-step procedure, tools and torque values are in KB-0207."]),
        ("Configuration backup", ["The portal keeps the last 10 configuration backups. Download one before any firmware update."]),
    ],
    trouble=[
        ("No internet on WAN1", ["Check the WAN1 LED. Amber means link without internet.", "Restart the modem, then the NX-100.", "Open Diagnostics in the portal and run the WAN health check."]),
        ("Device offline in the portal", ["Check that the Cloud LED is green.", "Confirm that outbound TCP 443 is allowed upstream.", "Restart the unit."]),
        ("Unit restarts or powers off by itself", ["Note the Status LED pattern.", "Read the event log in the portal and look up the error code in section 8.", "Follow the action given for that code."]),
        ("Admin account locked", ["The account locks after 5 wrong passwords.", "Wait 15 minutes, or follow the recovery procedure in KB-0644."]),
    ],
    errors=[
        ("NXE-4102", "Thermal protection trip", "Status LED blinks red 4 times, then the unit powers off.",
         "The controller measured an internal temperature above the safe limit and switched the unit off to protect the hardware.",
         "Let the unit cool for 20 minutes and power it on. If the code returns, follow KB-0207."),
        ("NXE-4107", "Blower speed sensor warning", "Status LED amber. The unit keeps running.",
         "The blower reports a speed below the expected range.", "Plan a replacement. See KB-0207."),
        ("NXE-3301", "WAN link flapping", "WAN LED toggles between green and off.", "The uplink lost carrier more than 5 times in 10 minutes.", "Replace the cable and check the modem port."),
        ("NXE-6110", "Certificate expired", "Cloud LED blinks. The portal shows the device as untrusted.", "The device certificate passed its expiry date.", "Renew the certificate as described in KB-0733."),
        ("NXE-6204", "Administrator account locked", "Login page shows 'locked'.", "Five consecutive wrong passwords were entered.", "Wait 15 minutes or follow KB-0644."),
    ],
    parts=[("PN-1220", "Blower module, rear panel, 12 V", "Not hot-swappable: power the unit down first"),
           ("PN-1101", "12 V DC power adapter", "Also used by the NX-P3 accessory kit"),
           ("PN-1330", "Rack ear kit", "Two ears and four screws"), ("PN-1405", "RJ45 console cable", "1.5 m")],
    specs=[("Routing throughput", "2.4 Gbps"), ("Maximum sessions", "400,000"), ("Memory", "4 GB"), ("Storage", "16 GB eMMC"),
           ("Power", "12 V DC, 18 W typical"), ("Operating temperature", "0 to 40 degrees C"), ("Dimensions", "230 x 160 x 44 mm"), ("Weight", "820 g")],
    history=[("3.0", "Initial release."), ("3.1", "Added WAN failover and the Balanced mode."), ("3.2", "Improved thermal management and added the blower speed warning.")],
    related=["KB-0101 Getting started with the Nimbus portal", "KB-0207 Thermal protection and blower or fan module replacement",
             "KB-0644 Factory reset and recovery", "KB-0733 Remote access and security hardening", "KB-0840 Cleaning and environmental requirements"],
)

NX200 = dict(
    family="nx200-poe-switch-manual", version="2.4", product="NX-200 PoE Switch",
    intro=("The Nimbus NX-200 is a 24-port managed PoE+ switch with four SFP+ uplinks, designed to power and connect access points, "
           "cameras and phones. This manual covers installation, configuration, maintenance, troubleshooting and the error codes of firmware 2.x. "
           "Longer procedures are published as numbered knowledge-base articles (KB)."),
    use=("The NX-200 supplies up to 240 W of PoE across 24 ports and connects to the network core through SFP+ uplinks. It is intended for rack mounting in a ventilated room or cabinet."),
    box=["NX-200 PoE Switch", "Power cord", "Rack ears (PN-2105)", "SFP+ dust covers", "Quick start card"],
    electrical=["The internal power supply (PN-2210) accepts 100 to 240 V AC and provides a 240 W PoE budget.", "Use a grounded outlet. Do not use extension cords."],
    environment=["Operating temperature 0 to 45 degrees C.", "Allow 15 cm clear space at the sides. Airflow is front-to-back through the exhaust fan module.",
                 "At a PoE load above 200 W keep the room below 35 degrees C."],
    ports=["Ports 1 to 24: 1 GbE PoE+ (802.3at, up to 30 W per port)", "Ports 25 to 28: SFP+ uplinks", "CONSOLE: RJ45 serial", "MGMT: out-of-band 1 GbE"],
    leds=["Power: green = on", "PoE: green = budget below 80 percent, amber = above 80 percent, red = budget exceeded",
          "Fan: green = normal, amber = speed warning, red = failed", "Port LEDs: green = link, amber = PoE active"],
    mount=["Attach the rack ears (PN-2105).", "Slide the switch into the rack and secure it with four screws.", "Leave one rack unit free above and below for airflow."],
    poweron=["Connect the power cord.", "Wait for the Power LED to turn green (about 60 seconds).", "Claim the switch in the Nimbus portal with the code on the label."],
    config=[
        ("VLANs", ["Create VLANs in the portal under Switch, then VLANs. Each port can have one untagged VLAN and several tagged VLANs.", "Design guidance for isolating cameras is in KB-0702."]),
        ("PoE priority", ["Each port has a priority: Critical, High, Normal or Low.", "When the budget is exceeded the switch removes power from the lowest priority ports first.", "Budget planning is explained in KB-0529."]),
        ("Uplinks and optics", ["Ports 25 to 28 accept SFP+ transceivers from the supported list in KB-0912. Unlisted optics are rejected."]),
        ("Firmware update", ["Update from the portal. The switch reboots once; PoE devices lose power for about 90 seconds."]),
    ],
    maintenance=[
        ("Cleaning", ["Vacuum the air inlets every 6 months. See KB-0840 for environment limits."]),
        ("Exhaust fan module", ["The exhaust fan module (PN-1220) is hot-swappable and is replaced from the rear of the chassis.", "The complete procedure is in KB-0207."]),
        ("Power supply", ["The internal power supply (PN-2210) is replaced by Nimbus service only."]),
    ],
    trouble=[
        ("Ports have no PoE power", ["Check the PoE LED. Red means the budget is exceeded.", "Open Switch, then Power in the portal and read the per-port draw.", "Lower the priority of non-essential devices."]),
        ("Uplink does not come up", ["Check that the transceiver is on the supported list.", "Reseat the transceiver.", "Read the event log for the error code."]),
        ("Switch reboots by itself", ["Check the Fan LED.", "Read the event log and look up the code in section 8."]),
    ],
    errors=[
        ("NXE-4102", "Thermal protection trip", "Fan LED red, all PoE ports lose power, then the switch restarts.",
         "The controller measured an internal temperature above the safe limit and removed PoE power to protect the hardware.", "Cool the room, check the airflow, then follow KB-0207."),
        ("NXE-5230", "Transceiver not recognised", "Uplink LED off, event log entry on ports 25 to 28.", "The inserted SFP+ module is not on the supported list.", "See KB-0912."),
        ("NXE-5301", "PoE budget exceeded", "PoE LED red. The lowest priority ports are switched off.", "The sum of requested power is above the 240 W budget.", "See KB-0529."),
        ("NXE-5410", "Loop detected", "Port LED blinks amber; the port is blocked.", "The same MAC address was seen on two ports.", "Remove the loop. See KB-0702."),
        ("NXE-6110", "Certificate expired", "Portal shows the switch as untrusted.", "The device certificate passed its expiry date.", "Renew it as described in KB-0733."),
    ],
    parts=[("PN-1220", "Exhaust fan module, 12 V", "Hot-swappable, tray mounted, replace from the rear"),
           ("PN-2210", "Internal power supply, 320 W", "Service replacement only"), ("PN-2105", "Rack ear kit", "Two ears and screws"),
           ("PN-2301", "Midspan PoE injector, 30 W", "For devices that would exceed the switch budget")],
    specs=[("Switching capacity", "128 Gbps"), ("PoE budget", "240 W total, 30 W per port"), ("Uplinks", "4 x SFP+"), ("Memory", "2 GB"),
           ("Power", "100-240 V AC"), ("Operating temperature", "0 to 45 degrees C"), ("Dimensions", "440 x 260 x 44 mm"), ("Weight", "3.9 kg")],
    history=[("2.0", "Initial release."), ("2.2", "Added PoE priority levels."), ("2.4", "Added the loop detection code NXE-5410 and the fan speed warning.")],
    related=["KB-0207 Thermal protection and blower or fan module replacement", "KB-0311 Interchangeable parts matrix", "KB-0529 PoE budget planning",
             "KB-0702 VLAN design for camera isolation", "KB-0912 SFP+ and uplink optics compatibility"],
)

NXC5 = dict(
    family="nxc5-camera-manual", version="1.8", product="NX-C5 Camera",
    intro=("The Nimbus NX-C5 is a 4 megapixel outdoor network camera with infrared night vision and local microSD storage. "
           "This manual covers installation, configuration, maintenance, troubleshooting and the error codes of firmware 3.x. Longer procedures are published as KB articles."),
    use="The NX-C5 streams video to the Nimbus portal and to local recorders, and stores a rolling buffer on a microSD card. It is powered through PoE and is rated for outdoor use.",
    box=["NX-C5 Camera", "Mounting bracket (PN-3402)", "Sunshield (PN-3301)", "Weatherproof RJ45 gland", "Quick start card"],
    electrical=["The camera uses 802.3at PoE and draws 12.9 W maximum with the infrared illuminator on.", "Do not power the camera from a source above 57 V."],
    environment=["Operating temperature minus 30 to 50 degrees C.", "The housing is rated IP67. Fit the weatherproof gland before applying power."],
    ports=["LAN: 1 GbE RJ45 with PoE input", "MicroSD slot (up to 256 GB)", "RESET: recessed pinhole button"],
    leds=["Status LED: green = streaming, blue = starting, amber = warning, red = fault", "The infrared illuminator turns on automatically in low light."],
    mount=["Mark the drill holes with the bracket (PN-3402).", "Fix the bracket and attach the camera.", "Fit the sunshield (PN-3301).", "Route the cable through the gland and tighten it."],
    poweron=["Connect the camera to a PoE port.", "Wait for the Status LED to turn blue, then green.", "Claim the camera in the Nimbus portal."],
    config=[
        ("Stream profiles", ["Three profiles are available: High (4 MP, 15 fps), Balanced (1080p, 15 fps) and Low (720p, 10 fps).", "The portal uses Balanced by default."]),
        ("Recording schedule", ["Recording to the microSD card can be continuous, motion-triggered or scheduled.", "Schedules are created under Camera, then Recording."]),
        ("Night vision", ["Night mode switches automatically. Disable the illuminator if reflections from a nearby window disturb the image."]),
        ("Firmware update", ["Updates are offered in the portal. The camera restarts once and is offline for about 2 minutes.", "Release notes are published as KB articles."]),
    ],
    maintenance=[
        ("Lens and window cleaning", ["Clean the lens window with a soft cloth and water. Do not use solvents."]),
        ("Storage housekeeping", ["The camera maintains the microSD card automatically. Scheduling behaviour is described in KB-0412."]),
        ("Replacing the sunshield", ["Order PN-3301 and fit it with the two clips."]),
    ],
    trouble=[
        ("Image is blurry at night", ["Clean the lens window.", "Check for spider webs in front of the illuminator.", "Reduce the illuminator strength."]),
        ("Camera offline", ["Check the PoE port on the switch.", "Check the Status LED.", "Read the event log."]),
    ],
    errors=[
        ("NXE-7001", "Storage card error", "Status LED amber. Recording to the card stops.", "The microSD card is missing, full or unreadable.", "Reinsert or replace the card."),
        ("NXE-7105", "Lens heater fault", "Status LED amber in cold weather.", "The lens heater current is outside range.", "Contact support with the serial number."),
        ("NXE-6110", "Certificate expired", "The portal shows the camera as untrusted.", "The device certificate passed its expiry date.", "Renew it as described in KB-0733."),
    ],
    parts=[("PN-3301", "Sunshield", "Two clips"), ("PN-3402", "Mounting bracket", "Wall and pole"), ("PN-3510", "IR window kit", "Replacement window and seal")],
    specs=[("Sensor", "4 MP CMOS"), ("Lens", "2.8 mm, 105 degree field of view"), ("Infrared range", "30 m"), ("PoE", "802.3at, 12.9 W maximum"),
           ("Storage", "microSD up to 256 GB"), ("Protection", "IP67"), ("Dimensions", "Diameter 92 mm, length 168 mm"), ("Weight", "540 g")],
    history=[("1.0", "Initial release."), ("1.5", "Added motion-triggered recording."), ("1.8", "Added the lens heater diagnostics.")],
    related=["KB-0412 Streams interrupted at night after updating to 3.2.x", "KB-0518 Firmware 3.3.0 release notes", "KB-0529 PoE budget planning", "KB-0702 VLAN design for camera isolation"],
)

NXP3 = dict(
    family="nxp3-power-module-manual", version="1.2", product="NX-P3 Power Module",
    intro=("The Nimbus NX-P3 is a 600 VA line-interactive power module that keeps the NX-100 and NX-200 running during short power cuts. "
           "This manual covers installation, maintenance, troubleshooting and error codes. Sizing guidance is published in KB-0601."),
    use="The NX-P3 provides battery backup for network equipment in a cabinet or on a shelf. It is not intended for servers or motors.",
    box=["NX-P3 Power Module", "Battery pack (PN-4100)", "Two IEC output cables", "Quick start card"],
    electrical=["Output rating 600 VA / 360 W.", "Do not connect laser printers or heaters.", "The battery pack contains lead-acid cells; recycle according to local rules."],
    environment=["Operating temperature 0 to 40 degrees C.", "Keep 10 cm clear around the vents."],
    ports=["Input: IEC C14", "Outputs: 4 x IEC C13", "USB-B: monitoring"], leds=["Mains: green = input power present", "Battery: green = charged, amber = discharging, red = replace battery", "Overload: red = output above rating"],
    mount=["Place the module on a flat shelf or in the cabinet floor.", "Fit the battery pack (PN-4100) and close the cover."], poweron=["Connect the input cable.", "Charge for 8 hours before first use.", "Connect the NX-100 and NX-200 to the outputs."],
    config=[("Monitoring", ["Connect the USB cable to the NX-100 service port to see battery state in the Nimbus portal."]),
            ("Runtime", ["Runtime depends on the connected load. Use the sizing tables in KB-0601."])],
    maintenance=[("Battery replacement", ["Replace the battery pack (PN-4100) every 3 to 4 years or when the Battery LED is red."]), ("Self-test", ["The module runs a self-test every 14 days."])],
    trouble=[("Module beeps every 30 seconds", ["The module is running on battery.", "Check the mains input."]), ("Runtime is shorter than expected", ["Check the connected load.", "Replace an old battery pack."])],
    errors=[("NXE-8101", "Battery degraded", "Battery LED red.", "The battery capacity is below 60 percent.", "Replace the battery pack PN-4100."),
            ("NXE-8205", "Output overload", "Overload LED red and a continuous beep.", "The connected load is above 360 W.", "Remove load. See KB-0601.")],
    parts=[("PN-4100", "Battery pack, 12 V 9 Ah x 2", "Replace as a pair"), ("PN-1101", "12 V DC adapter", "Accessory kit shared with the NX-100")],
    specs=[("Capacity", "600 VA / 360 W"), ("Typical runtime at 40 W", "55 minutes"), ("Recharge time", "8 hours"), ("Dimensions", "300 x 100 x 160 mm"), ("Weight", "5.2 kg")],
    history=[("1.0", "Initial release."), ("1.2", "Added USB monitoring in the portal.")],
    related=["KB-0601 UPS sizing and runtime", "KB-0529 PoE budget planning"],
)


# =====================================================================================================================
# WIKI ARTICLES (detailed, numbered sections). Note: KB-0207 never repeats the error codes; KB-0311 never says "fan".
# =====================================================================================================================
def render_article(kb: str, title: str, applies: str, sections: list[tuple[str, list[str]]], related: list[str]) -> str:
    o = [f"# {title}", f"Article {kb}. Applies to: {applies}.", ""]
    for i, (h, lines) in enumerate(sections, 1):
        o += [f"## {i}. {h}"] + lines + [""]
    o += ["## Related", ""] + bullets(related)
    return "\n".join(o)


WIKI = [
    ("KB-0101", "Getting started with the Nimbus portal", "all Nimbus Edge products", [
        ("Create an account", ["Open the portal and choose Sign up. Confirm your email address with the code we send.", "Create an organisation; every device you claim belongs to it."]),
        ("Claim a device", steps(["Choose Add device.", "Enter the claim code on the bottom label of the product.", "Wait for the device to appear. This takes up to 2 minutes.", "Assign the device to a site."])),
        ("Roles and access", ["Owner can manage billing. Admin can change configuration. Viewer can read dashboards and logs.", "Use the Viewer role for installers who only need the status page."]),
        ("Where to find logs", ["Every device keeps an event log. Open the device, then Events. Error codes are listed with a timestamp.", "Download the log before contacting support."]),
    ], ["KB-0644 Factory reset and recovery", "KB-0733 Remote access and security hardening"]),

    ("KB-0207", "Thermal protection and blower or fan module replacement", "NX-100 Edge Router and NX-200 PoE Switch", [
        ("Symptoms", ["The unit powers itself off or restarts at random, sometimes after running for several hours.", "The chassis is hot to the touch and the airflow at the rear is weak or absent.",
                      "The Status LED, or the Fan LED on a switch, blinks red before the unit stops."]),
        ("Likely causes", ["Dust has blocked the front air inlet or the filter.", "The airflow module has worn out. It is rated for 50,000 hours and is the most common cause.", "The room or cabinet is too warm (above 40 degrees C for the router, 45 for the switch)."]),
        ("Before you start", ["Allow 20 minutes. You need a T10 Torx driver, an anti-static strap and the replacement airflow module, part PN-1220.", "Download the current configuration from the portal. Nothing in the procedure erases it."]),
        ("Replacement procedure for the NX-100", steps(["Power the router down and unplug the 12 V adapter.", "Remove the four T10 screws on the rear panel.",
             "Slide the panel out and disconnect the blower connector.", "Lift the old blower module out and note the airflow arrow.", "Seat the new PN-1220 with the arrow pointing to the rear.",
             "Reconnect the connector and refit the panel. Tighten the four screws to 0.8 N m. Do not overtighten.", "Reconnect the adapter and power on."])),
        ("Replacement procedure for the NX-200", steps(["Leave the switch running. The module is hot-swappable.", "Release the two thumb latches on the rear tray.", "Pull the module straight out.",
             "Slide the new PN-1220 in until the latches click.", "The Fan LED turns green within 10 seconds."])),
        ("Verification", ["Within 10 minutes the internal temperature should read below 55 degrees C in the portal, under Device, then Health.", "Leave the unit running for 24 hours and confirm that it did not restart."]),
        ("If the problem returns", ["Check the room temperature and clear any blocked inlets; see KB-0840.", "If a new module does not help, start a warranty return as described in KB-0815."]),
    ], ["KB-0311 Interchangeable parts matrix", "KB-0840 Cleaning and environmental requirements", "KB-0815 Warranty and RMA process", "TKT-3001", "TKT-3003", "TKT-3006"]),

    ("KB-0311", "Interchangeable parts matrix", "all Nimbus Edge products", [
        ("How to read this matrix", ["Each row is one part number with the models it fits and a swap note.", "Check the note before swapping."]),
        ("Cooling parts", ["PN-1220: 12 V module, 80 mm. Fits NX-100 (power down before swapping) and NX-200 (live swap).", "Taken from either model it fits the other without changes."]),
        ("Power parts", ["PN-1101: 12 V adapter, 36 W. Fits NX-100 and the NX-P3 accessory kit.", "PN-2210: internal supply, 320 W. Fits NX-200 only."]),
        ("Mounting parts", ["PN-1330: rack ears, NX-100. PN-2105: rack ears, NX-200. Not interchangeable.", "PN-3402: bracket, NX-C5 only."]),
        ("Ordering", ["Quote the part number. Shipping takes 3 working days.", "Warranty repairs: see KB-0815."]),
    ], ["KB-0207 Thermal protection and blower or fan module replacement", "KB-0601 UPS sizing and runtime"]),

    ("KB-0412", "Streams interrupted at night after updating to 3.2.x", "NX-C5 Camera, firmware 3.2.0 and 3.2.1", [
        ("Symptoms", ["Live view freezes for between 30 and 90 seconds at about the same time every night, often shortly after 02:00.", "Recordings show a gap of the same length. Nothing is logged as an error."]),
        ("Cause", ["From 3.2.0 the camera runs its storage housekeeping and the video encoder on the same processor core.", "While housekeeping runs, the encoder is starved and the stream stalls."]),
        ("Workaround until you can update", steps(["Open Camera, then Recording.", "Create a schedule profile that pauses recording to the microSD card between 01:55 and 02:10.", "Apply the profile. Live view is unaffected after this change."])),
        ("Permanent fix", ["A firmware release removes the contention and adds a setting to choose when housekeeping runs. It is described in KB-0518.", "Update from the portal under Camera, then Firmware."]),
        ("Check that it worked", ["After the update, watch the event log for three nights. No gaps should appear."]),
    ], ["KB-0518 Firmware 3.3.0 release notes", "TKT-3020", "TKT-3021"]),

    ("KB-0518", "Firmware 3.3.0 release notes", "NX-C5 Camera and NX-100 Edge Router", [
        ("Highlights", ["Maintenance window setting: choose when the device performs scheduled housekeeping. The default is 03:30 local time.", "The video encoder now runs on its own processor core and no longer pauses while housekeeping is active."]),
        ("Where to find the setting", ["Open the device in the portal, then System, then Schedule, then Maintenance window.", "Choose a time with little activity and save."]),
        ("Fixed issues", ["Encoder stall during scheduled housekeeping on firmware 3.2.0 and 3.2.1.", "Blower speed warning sometimes shown after a cold start on the NX-100.", "Time zone was not applied after a factory reset."]),
        ("Known issues", ["The first housekeeping run after the update can take up to 10 minutes.", "Downgrading to 3.2.x removes the Maintenance window setting."]),
        ("How to update", steps(["Back up the configuration.", "Open Firmware in the portal and choose 3.3.0.", "Wait for the device to restart (about 2 minutes for a camera, 4 for the router)."])),
    ], ["KB-0412 Streams interrupted at night after updating to 3.2.x"]),

    ("KB-0529", "PoE budget planning", "NX-200 PoE Switch and the devices it powers", [
        ("How the budget works", ["The switch has a fixed power budget shared by all ports. Each powered device requests power by class when it connects.", "A device that asks for more than the budget leaves is refused or switched off."]),
        ("Reading the budget", ["Open the switch in the portal and choose Power. The page shows requested power, actual draw and headroom per port.", "Keep actual draw below 80 percent of the budget for stable operation."]),
        ("When the budget is exceeded", steps(["Check which ports are switched off. The lowest priority ports go first.", "Lower the priority of non-essential devices such as phones or guest access points.", "Move one or more devices to a midspan injector, part PN-2301.", "Add a second switch for further devices."])),
        ("Planning a new installation", ["Add up the maximum draw of every device. Infrared illuminators and heaters raise the draw above the typical value.", "Leave 20 percent headroom."]),
        ("Camera loads", ["An outdoor camera with its illuminator on draws about 13 W. Eighteen of them already use almost the whole budget."]),
    ], ["KB-0601 UPS sizing and runtime", "TKT-3040", "TKT-3041"]),

    ("KB-0601", "UPS sizing and runtime", "NX-P3 Power Module with NX-100 and NX-200", [
        ("Why size the module", ["Runtime depends on the load. A module that is too small trips its overload protection; one that is too large wastes money."]),
        ("Typical loads", ["NX-100: 18 W. NX-200 with 12 cameras: about 190 W. NX-C5 camera: 13 W each when powered by the switch."]),
        ("Runtime table", bullets(["40 W: about 55 minutes", "100 W: about 20 minutes", "190 W: about 9 minutes", "360 W: protection trips"])),
        ("Recommendation", ["Power the router from the module. Power the switch only if the PoE load is below 190 W, otherwise add a second module."]),
        ("Battery ageing", ["Capacity falls by about 10 percent a year. Replace the battery pack (PN-4100) after 3 to 4 years."]),
    ], ["KB-0529 PoE budget planning"]),

    ("KB-0644", "Factory reset and recovery", "NX-100 Edge Router and NX-200 PoE Switch", [
        ("Before you reset", ["A reset removes the configuration. Download a backup from the portal first if the device is reachable.", "A reset does not change the firmware version."]),
        ("Reset the NX-100", steps(["Leave the unit powered on.", "Press and hold the recessed RESET button with a paperclip for 10 seconds.", "Release when the Status LED blinks amber.", "Wait 3 minutes for the unit to restart."])),
        ("Reset the NX-200", steps(["Connect to the CONSOLE port at 115200 baud.", "Type the command factory-reset and confirm.", "The switch restarts in about 2 minutes."])),
        ("Recover from a locked administrator account", steps(["Wait 15 minutes. The lock clears by itself.", "If you cannot wait, do the reset above.", "After the reset, claim the device again and restore the last backup from the portal."])),
        ("Recover from a failed firmware update", ["Hold RESET while applying power, release after 10 seconds, and the unit starts in recovery mode.", "Upload the firmware image from the portal."]),
    ], ["KB-0101 Getting started with the Nimbus portal"]),

    ("KB-0702", "VLAN design for camera isolation", "NX-200 PoE Switch and NX-C5 Camera", [
        ("Why isolate cameras", ["Cameras should not be able to reach office computers or the internet directly."]),
        ("Recommended layout", bullets(["VLAN 10: office", "VLAN 20: cameras (untagged on the camera ports)", "VLAN 30: guest"])),
        ("Steps", steps(["Create the three VLANs under Switch, then VLANs.", "Set the camera ports to VLAN 20 untagged.", "On the router, create a rule that allows the recorder to reach VLAN 20 and blocks everything else."])),
        ("Loop protection", ["Enable loop detection so that a mistaken patch cable blocks the port instead of the whole network.", "Leave it on after the installation is finished, because loops usually appear months later when someone adds a cable."]),
    ], ["KB-0529 PoE budget planning"]),

    ("KB-0733", "Remote access and security hardening", "all Nimbus Edge products", [
        ("Remote access", ["Use the portal for remote administration. Do not forward ports to the device."]),
        ("Passwords and accounts", ["Use a unique administrator password of at least 14 characters.", "Remove accounts of people who left the organisation."]),
        ("Certificates", ["Each device holds a certificate that the portal renews automatically 30 days before it expires.", "If a device was powered off for a long time, renew it manually from Device, then Security, then Renew certificate."]),
        ("Audit", ["Review the audit log monthly for changes to firewall rules."]),
    ], ["KB-0101 Getting started with the Nimbus portal"]),

    ("KB-0815", "Warranty and RMA process", "all Nimbus Edge products", [
        ("Coverage", ["Hardware is covered for 3 years from the purchase date. Batteries are covered for 1 year."]),
        ("Start a return", steps(["Open a case in the portal and attach the event log.", "Quote the serial number and the part numbers involved.", "Print the return label."])),
        ("What is not covered", ["Damage from liquids, lightning or use outside the operating temperature.", "Units whose seals or labels were removed by anyone other than our service staff are also excluded."]),
        ("Turnaround", ["A replacement ships within 2 working days of receiving the unit."]),
    ], ["KB-0207 Thermal protection and blower or fan module replacement"]),

    ("KB-0840", "Cleaning and environmental requirements", "NX-100, NX-200 and NX-P3", [
        ("Why it matters", ["Dust and heat shorten the life of moving parts and can cause the unit to protect itself by switching off."]),
        ("Cleaning interval", ["Clean the air inlets every 6 months; every 3 months in dusty rooms or workshops."]),
        ("How to clean", steps(["Power down equipment that is not hot-swappable.", "Use a soft brush and a vacuum cleaner on low power.", "Never blow compressed air into the unit; it can spin the rotor too fast."])),
        ("Room requirements", ["Keep the ambient temperature below 35 degrees C when the unit is under heavy load.", "Do not stack equipment directly on top of the unit."]),
    ], ["KB-0207 Thermal protection and blower or fan module replacement"]),

    ("KB-0912", "SFP+ and uplink optics compatibility", "NX-200 PoE Switch", [
        ("Supported optics", ["The switch accepts only the optics in the table below. Other optics are rejected to protect signal quality.",
                              *bullets(["PN-5110: 10G short-range, 300 m", "PN-5120: 10G long-range, 10 km", "PN-5130: 10G copper module, 30 m"])]),
        ("Installing an optic", steps(["Remove the dust cover.", "Push the module in until it clicks.", "Connect the fibre and wait for the port LED to turn green."])),
        ("Third-party optics", ["Third-party optics may work on other equipment but are not supported on this switch and the port stays down."]),
        ("Mixing speeds", ["A 1G optic in a 10G port is not supported."]),
    ], ["KB-0311 Interchangeable parts matrix", "TKT-3030", "TKT-3031"]),
]


# =====================================================================================================================
# TICKETS (informal). Hand-written chains first, then seeded filler.
# =====================================================================================================================
TICKETS = [
    # thermal protection (NXE-4102): 8 tickets crowd the keyword results; 4 of them name KB-0207
    (3001, "NX-100 Edge Router", "[2025-06-03] chat - cust nx-100 reboots every few hrs, status page says nxe-4102. vents clear. followed kb-0207, swapped the blower (pn-1220). stable 48h later. closed."),
    (3002, "NX-200 PoE Switch", "[2025-06-11] l2 - nx-200 dropped all poe ports mid shift, log shows nxe-4102. exhaust fan module was seized. hot swapped pn-1220 per kb0207 no downtime after. cust happy."),
    (3003, "NX-100 Edge Router", "[2025-06-19] email - 3rd nx-100 at same site w/ nxe-4102, cabinet full of dust. cleaned + new blower pn-1220 (see KB 0207). told cust to read kb-0840 about filters."),
    (3004, "NX-100 Edge Router", "[2025-06-25] walk-in - nx-100 randomly powers off. nxe-4102. no time to troubleshoot, swapped under rma. asap."),
    (3005, "NX-200 PoE Switch", "[2025-07-02] chat - nxe-4102 on nx-200 during heatwave, ambient 41c. moved it to the cooled rack, ok since."),
    (3006, "NX-100 Edge Router", "[2025-07-08] l2 - nxe-4102 + loud noise first. replaced blower pn1220, kb-0207 step 6 torque spec is easy to miss (0.8 nm). ok."),
    (3007, "NX-100 Edge Router", "[2025-07-15] chat - nxe-4102 again. cust refuses to open the box. rma'd."),
    (3008, "NX-100 Edge Router", "[2025-07-22] email - nxe-4102 on fw 3.1. upgrading to 3.2 didnt help, hw swap needed."),
    (3009, "NX-100 Edge Router", "[2025-07-29] chat - nxe-4107 blower speed warning, unit still up. ordered pn-1220 per kb-0207, cust will swap on weekend."),
    # part number bridge (PN-1220 described as 'exhaust fan' on the switch and 'blower' on the router)
    (3010, "NX-200 PoE Switch", "[2025-08-04] l2 - swapped exhaust fan module on nx-200 (pn-1220), hot swap worked fine, no reboot."),
    (3011, "NX-100 Edge Router", "[2025-08-06] chat - cust took a spare pn1220 from the nx-200 stock for the nx-100 blower. fits fine but the router must be powered down first. told them."),
    # nightly camera freeze (2am) after 3.2.x
    (3020, "NX-C5 Camera", "[2025-09-12] chat - nx-c5 live view freezes ~2am every night since 3.2.0. recordings have gaps. kb-0412 workaround applied, helps."),
    (3021, "NX-C5 Camera", "[2025-09-15] email - same as 3020, 3 cams at the warehouse, all stall around 2am. kb0412 says wait for the next firmware."),
    (3022, "NX-C5 Camera", "[2025-09-20] l2 - cust on 3.2.1, stream stalls 02:00-02:02 daily. suggested pausing sd recording 01:55-02:10 until upgrade (kb 0412)."),
    (3023, "NX-C5 Camera", "[2025-10-02] chat - upgraded to 3.3.0 (kb-0518) and the nightly freeze is gone. cust confirms 3 nights clean."),
    # optics (NXE-5230)
    (3030, "NX-200 PoE Switch", "[2025-09-01] chat - nxe-5230 after cust swapped the uplink for a 3rd party one. kb0912 says only listed optics work. sent them the list."),
    (3031, "NX-200 PoE Switch", "[2025-09-03] email - nxe-5230 on port 25, old sfp from another vendor. replaced w/ pn-5110 per kb-0912. link up."),
    (3032, "NX-200 PoE Switch", "[2025-09-09] chat - nxe-5230 again, cust has mixed optics. no kb link, just swapped one."),
    (3033, "NX-200 PoE Switch", "[2025-09-14] l2 - nxe-5230 flapping on port 27. reseated, still down. rma."),
    # PoE budget (NXE-5301)
    (3040, "NX-200 PoE Switch", "[2025-09-22] chat - nxe-5301 when the 4th ptz cam went in. lowered prio on the guest ap per kb-0529. ok."),
    (3041, "NX-200 PoE Switch", "[2025-09-25] email - nxe-5301 after cust added 2 cams. total draw 262w. used a midspan injector pn-2301 for the extra ones (kb0529)."),
    (3042, "NX-200 PoE Switch", "[2025-09-27] chat - nxe-5301, cust unplugged a phone and it went away. no ref."),
    # account lockout recovery referenced by ticket id
    (3050, "NX-100 Edge Router", "[2025-10-10] chat - forgot admin pw on the nx-100, nxe-6204 on the login page. waited 15 min, ok."),
    (3051, "NX-100 Edge Router", "[2025-10-12] email - nxe-6204 again, cust cant wait. reset it."),
    (3052, "NX-100 Edge Router", "[2025-10-14] chat - cust locked out of nx-100 admin after 5 wrong pw. did the lockout fix from kb-0644 (reset pinhole 10s, restore config from the portal backup). back in."),
]

FILLER = [
    ("NX-200 PoE Switch", "cust cant see vlan 20 from the recorder. tagged vs untagged on the port, fixed. {code}", "NXE-5410"),
    ("NX-200 PoE Switch", "loop alarm after someone patched two ports together. removed the cable. {code}", "NXE-5410"),
    ("NX-100 Edge Router", "wan1 flapping every few min. cable swapped, ok. {code}", "NXE-3301"),
    ("NX-100 Edge Router", "portal says device untrusted after a long power off. renewed the certificate. {code}", "NXE-6110"),
    ("NX-C5 Camera", "sd card full, recording stopped. new card. {code}", "NXE-7001"),
    ("NX-C5 Camera", "lens heater fault in winter, sent for repair. {code}", "NXE-7105"),
    ("NX-P3 Power Module", "battery led red after 4 years. new battery pack pn-4100. {code}", "NXE-8101"),
    ("NX-P3 Power Module", "continuous beep, cust plugged a laser printer in. removed it. {code}", "NXE-8205"),
    ("NX-C5 Camera", "image blurry at night, spider web on the window. cleaned.", ""),
    ("NX-100 Edge Router", "cust asked how to load balance wan1 and wan2. portal routing page, balanced mode.", ""),
    ("NX-200 PoE Switch", "how many ports can be critical priority? all of them, but budget rules still apply.", ""),
    ("NX-P3 Power Module", "runtime question, 40w load gives about 55 min.", ""),
]
OPENERS = ["chat -", "email -", "l2 -", "walk-in -", "social dm -"]
CLOSERS = ["closed.", "cust ok.", "will monitor.", "told cust to reply if it comes back."]


def make_filler(rng: random.Random, n: int) -> list[tuple[int, str, str]]:
    out, tid = [], 3060
    for _ in range(n):
        product, text, code = rng.choice(FILLER)
        y, m, d = 2025, rng.randint(6, 11), rng.randint(1, 28)
        out.append((tid, product, f"[{y}-{m:02d}-{d:02d}] {rng.choice(OPENERS)} {text.format(code=code.lower())} {rng.choice(CLOSERS)}".replace("  ", " ")))
        tid += 1
    return out


# =====================================================================================================================
# QUESTIONS: what a keyword + vector search cannot reach, and what the graph reaches by following identifiers
# =====================================================================================================================
QUESTIONS = [
    dict(id="G1", kind="graph", question="NX-100 shows NXE-4102, what is the fix?",
         expected_doc_ids=["kb-0207@1.0"], hops=1, graph_path="NXE-4102 -> manual 8.1 / tickets 3001, 3003, 3006 -> 'see KB-0207' -> KB-0207",
         why_hybrid_fails="Eight tickets and the manual name NXE-4102, so they fill the top results. KB-0207 never contains the error code and describes the repair in different words.",
         why_graph_works="A top result says 'see KB-0207'; the graph follows that identifier to the article that holds the procedure."),
    dict(id="G2", kind="graph", question="NX-200 exhaust fan, reusable elsewhere?",
         expected_doc_ids=["kb-0311@1.0", "nx100-edge-router-manual@3.2"], hops=1, graph_path="NX-200 manual 'exhaust fan module PN-1220' -> shared part PN-1220 -> KB-0311 / NX-100 manual",
         why_hybrid_fails="The NX-100 manual and KB-0311 call the part 'blower' or 'airflow module', never 'exhaust fan', so a keyword or vector match on 'exhaust fan' stays inside the NX-200 documents.",
         why_graph_works="The NX-200 chunk names PN-1220; the graph follows the shared part number to the other documents that name it."),
    dict(id="G3", kind="graph", question="NX-C5 live view freezes at 2am every night, is there a permanent fix?",
         expected_doc_ids=["kb-0518@1.0"], hops=2, graph_path="tickets 3020-3022 -> KB-0412 -> 'fix in KB-0518' -> KB-0518 (release notes)",
         why_hybrid_fails="The tickets and KB-0412 describe the symptom and match the question. The release notes that contain the fix talk about 'encoder' and 'housekeeping' and are not lexically close.",
         why_graph_works="Two hops: symptom tickets point to KB-0412, KB-0412 points to KB-0518."),
    dict(id="G4", kind="graph", question="NX-200 throws NXE-5230 after I swapped the uplink. What do I need?",
         expected_doc_ids=["kb-0912@1.0"], hops=1, graph_path="NXE-5230 -> manual 8.2 / tickets 3030, 3031 -> 'KB-0912' -> KB-0912",
         why_hybrid_fails="The code appears in the manual and four tickets; KB-0912 does not contain the code and talks about 'optics', not 'uplink'.",
         why_graph_works="The manual entry and two tickets name KB-0912."),
    dict(id="G5", kind="graph", question="What was the lockout fix in TKT-3052?",
         expected_doc_ids=["kb-0644@1.0"], hops=1, graph_path="TKT-3052 -> 'lockout fix from kb-0644' -> KB-0644",
         why_hybrid_fails="The question names the ticket id, so keyword search finds the ticket itself; the article with the actual steps shares no words with the question.",
         why_graph_works="The ticket text names KB-0644 and the graph follows it."),
    dict(id="G6", kind="graph", question="NXE-5301 on my NX-200, what now?",
         expected_doc_ids=["kb-0529@1.0"], hops=1, graph_path="NXE-5301 -> manual 8.3 / tickets 3040, 3041 -> 'KB-0529' -> KB-0529",
         why_hybrid_fails="Three tickets and the manual name the code and fill the top results.",
         why_graph_works="The manual entry and two tickets name KB-0529."),
    dict(id="C1", kind="control", question="How do I factory reset the NX-100?", expected_doc_ids=["kb-0644@1.0", "nx100-edge-router-manual@3.2"], hops=0,
         graph_path="direct lexical match", why_hybrid_fails="", why_graph_works="Control: both pipelines should answer this."),
    dict(id="C2", kind="control", question="What is the maximum PoE power per port on the NX-200?", expected_doc_ids=["nx200-poe-switch-manual@2.4"], hops=0,
         graph_path="direct lexical match", why_hybrid_fails="", why_graph_works="Control: both pipelines should answer this."),
    dict(id="C3", kind="control", question="What are the dimensions of the NX-C5 camera?", expected_doc_ids=["nxc5-camera-manual@1.8"], hops=0,
         graph_path="direct lexical match", why_hybrid_fails="", why_graph_works="Control: both pipelines should answer this."),
    dict(id="A1", kind="abstain", question="What is the weather in Berlin today?", expected_doc_ids=[], hops=0,
         graph_path="none", why_hybrid_fails="", why_graph_works="Out of scope: both pipelines must abstain. A graph must not make unanswerable questions answerable."),
]


def questions_markdown() -> str:
    o = ["# Test questions: Hybrid RAG vs GraphRAG (Nimbus Edge knowledge base)", "",
         "Generated by `scripts/generate_graph_kb.py` from `graph_questions.json`. **These are designed expectations, not results.** "
         "Run `PYTHONPATH=src python3 -m graph_rag.kb_eval` to measure both pipelines on these questions; it writes `RESULTS.md`.", "",
         "A `graph` question is built so that the document holding the answer shares almost no words with the question, and is only "
         "reachable by following an identifier (article id, ticket id, part number) that appears in a document the search does find. "
         "`control` questions should work in both pipelines. `abstain` must be refused by both.", "",
         "| ID | Kind | Question | Expected source (any of) | Hops |", "|---|---|---|---|---|"]
    o += [f"| {q['id']} | {q['kind']} | {q['question']} | {', '.join(q['expected_doc_ids']) or '(none: must abstain)'} | {q['hops']} |" for q in QUESTIONS]
    o += ["", "## Why each graph question should fail in hybrid retrieval and work in GraphRAG", ""]
    for q in QUESTIONS:
        if q["kind"] != "graph":
            continue
        o += [f"### {q['id']} {q['question']}", f"- **Path:** {q['graph_path']}", f"- **Why hybrid fails:** {q['why_hybrid_fails']}", f"- **Why GraphRAG works:** {q['why_graph_works']}", ""]
    o += ["## Limits", "", "- The knowledge base is small and synthetic; a pass here shows the mechanism works, not how it scales.",
          "- GraphRAG only follows identifiers that are written in the text. It cannot connect a symptom to a fix that no document links.",
          "- If a `graph` question is answered by hybrid retrieval in your run, the vocabulary gap is too small and the question should be reworded, not the graph tuned."]
    return "\n".join(o) + "\n"


def main() -> None:
    kept = (ROOT / "RESULTS.md").read_text() if (ROOT / "RESULTS.md").exists() else None     # measured output of graph_rag.kb_eval
    if ROOT.exists():
        shutil.rmtree(ROOT)
    for spec in (NX100, NX200, NXC5, NXP3):
        write(f"manuals/{spec['family']}@{spec['version']}.md", f"{spec['family']}@{spec['version']}", spec["family"], spec["version"], "manual", spec["product"], render_manual(spec))
    for kb, title, applies, sections, related in WIKI:
        slug = kb.lower()
        known = [m["product"] for m in (NX100, NX200, NXC5, NXP3) if m["product"] in applies]
        product = min(known, key=applies.find) if known else "all"      # first product named in "Applies to"; otherwise applies to all
        write(f"wiki/{slug}.md", f"{slug}@1.0", slug, "1.0", "wiki", product, render_article(kb, title, applies, sections, related), ref_id=kb)
    rng = random.Random(SEED)
    for tid, product, text in TICKETS + make_filler(rng, 14):
        text = f"TKT-{tid} {product.split()[0]} {text}"      # real tickets carry their own id and the model in the text
        write(f"tickets/tkt-{tid}.md", f"tkt-{tid}@1.0", f"tkt-{tid}", "1.0", "ticket", product, text, ref_id=f"TKT-{tid}")
    (ROOT / "graph_questions.json").write_text(json.dumps(QUESTIONS, indent=1) + "\n")
    if kept:
        (ROOT / "RESULTS.md").write_text(kept)
    (ROOT / "test_questions.md").write_text(questions_markdown())
    (ROOT / "README.md").write_text(
        "# Nimbus Edge knowledge base (synthetic)\n\nA second, deliberately interlinked knowledge base used to demonstrate GraphRAG against hybrid search. "
        "Everything here is invented. Four long manuals, twelve detailed wiki articles and informal tickets, linked by:\n\n"
        "- **article ids** `KB-0207` (manuals and tickets say \"see KB-0207\")\n- **ticket ids** `TKT-3052`\n- **part numbers** `PN-1220` (the same part is called \"blower\" in one document and \"exhaust fan\" in another)\n"
        "- **error codes** `NXE-4102` (in manuals' section 8 and in many tickets, never in the articles)\n\n"
        "Files with front matter are documents; `graph_questions.json` / `test_questions.md` list the test questions. "
        "Regenerate with `python3 scripts/generate_graph_kb.py` (deterministic). Do not hand-edit generated files.\n")
    print(f"knowledge base written to {ROOT}")


if __name__ == "__main__":
    main()
