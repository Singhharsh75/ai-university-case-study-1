---
doc_id: nx200-poe-switch-manual@2.4
doc_family: nx200-poe-switch-manual
version: 2.4
source_type: manual
product: NX-200 PoE Switch
access: public
synthetic: true
---
The Nimbus NX-200 is a 24-port managed PoE+ switch with four SFP+ uplinks, designed to power and connect access points, cameras and phones. This manual covers installation, configuration, maintenance, troubleshooting and the error codes of firmware 2.x. Longer procedures are published as numbered knowledge-base articles (KB).

## 1 Overview
### 1.1 Intended use
The NX-200 supplies up to 240 W of PoE across 24 ports and connects to the network core through SFP+ uplinks. It is intended for rack mounting in a ventilated room or cabinet.

### 1.2 Package contents
- NX-200 PoE Switch
- Power cord
- Rack ears (PN-2105)
- SFP+ dust covers
- Quick start card

## 2 Safety information
### 2.1 General warnings
- Read this manual before installing or servicing the product.
- Installation and service must be done by trained personnel.
- Do not open the housing while the product is connected to mains or PoE power unless a procedure says so.
- Use only parts listed in section 9 or approved in a knowledge-base article.

### 2.2 Electrical safety
- The internal power supply (PN-2210) accepts 100 to 240 V AC and provides a 240 W PoE budget.
- Use a grounded outlet. Do not use extension cords.

### 2.3 Ventilation and operating environment
- Operating temperature 0 to 45 degrees C.
- Allow 15 cm clear space at the sides. Airflow is front-to-back through the exhaust fan module.
- At a PoE load above 200 W keep the room below 35 degrees C.

## 3 Hardware description
### 3.1 Ports and connectors
- Ports 1 to 24: 1 GbE PoE+ (802.3at, up to 30 W per port)
- Ports 25 to 28: SFP+ uplinks
- CONSOLE: RJ45 serial
- MGMT: out-of-band 1 GbE

### 3.2 Status LEDs
- Power: green = on
- PoE: green = budget below 80 percent, amber = above 80 percent, red = budget exceeded
- Fan: green = normal, amber = speed warning, red = failed
- Port LEDs: green = link, amber = PoE active

## 4 Installation
### 4.1 Mounting
1. Attach the rack ears (PN-2105).
2. Slide the switch into the rack and secure it with four screws.
3. Leave one rack unit free above and below for airflow.

### 4.2 First power-on
1. Connect the power cord.
2. Wait for the Power LED to turn green (about 60 seconds).
3. Claim the switch in the Nimbus portal with the code on the label.

## 5 Configuration
### 5.1 VLANs
Create VLANs in the portal under Switch, then VLANs. Each port can have one untagged VLAN and several tagged VLANs.
Design guidance for isolating cameras is in KB-0702.

### 5.2 PoE priority
Each port has a priority: Critical, High, Normal or Low.
When the budget is exceeded the switch removes power from the lowest priority ports first.
Budget planning is explained in KB-0529.

### 5.3 Uplinks and optics
Ports 25 to 28 accept SFP+ transceivers from the supported list in KB-0912. Unlisted optics are rejected.

### 5.4 Firmware update
Update from the portal. The switch reboots once; PoE devices lose power for about 90 seconds.

## 6 Maintenance
### 6.1 Cleaning
Vacuum the air inlets every 6 months. See KB-0840 for environment limits.

### 6.2 Exhaust fan module
The exhaust fan module (PN-1220) is hot-swappable and is replaced from the rear of the chassis.
The complete procedure is in KB-0207.

### 6.3 Power supply
The internal power supply (PN-2210) is replaced by Nimbus service only.

## 7 Troubleshooting
### 7.1 Ports have no PoE power
1. Check the PoE LED. Red means the budget is exceeded.
2. Open Switch, then Power in the portal and read the per-port draw.
3. Lower the priority of non-essential devices.

### 7.2 Uplink does not come up
1. Check that the transceiver is on the supported list.
2. Reseat the transceiver.
3. Read the event log for the error code.

### 7.3 Switch reboots by itself
1. Check the Fan LED.
2. Read the event log and look up the code in section 8.

## 8 Error codes
Every error is written to the event log with its code and shown on the status page.
### 8.1 NXE-4102 Thermal protection trip
Indicator: Fan LED red, all PoE ports lose power, then the switch restarts.
Meaning: The controller measured an internal temperature above the safe limit and removed PoE power to protect the hardware.
Action: Cool the room, check the airflow, then follow KB-0207.

### 8.2 NXE-5230 Transceiver not recognised
Indicator: Uplink LED off, event log entry on ports 25 to 28.
Meaning: The inserted SFP+ module is not on the supported list.
Action: See KB-0912.

### 8.3 NXE-5301 PoE budget exceeded
Indicator: PoE LED red. The lowest priority ports are switched off.
Meaning: The sum of requested power is above the 240 W budget.
Action: See KB-0529.

### 8.4 NXE-5410 Loop detected
Indicator: Port LED blinks amber; the port is blocked.
Meaning: The same MAC address was seen on two ports.
Action: Remove the loop. See KB-0702.

### 8.5 NXE-6110 Certificate expired
Indicator: Portal shows the switch as untrusted.
Meaning: The device certificate passed its expiry date.
Action: Renew it as described in KB-0733.

## 9 Spare parts and accessories
- PN-1220: Exhaust fan module, 12 V. Hot-swappable, tray mounted, replace from the rear
- PN-2210: Internal power supply, 320 W. Service replacement only
- PN-2105: Rack ear kit. Two ears and screws
- PN-2301: Midspan PoE injector, 30 W. For devices that would exceed the switch budget

## 10 Technical specifications
- Switching capacity: 128 Gbps
- PoE budget: 240 W total, 30 W per port
- Uplinks: 4 x SFP+
- Memory: 2 GB
- Power: 100-240 V AC
- Operating temperature: 0 to 45 degrees C
- Dimensions: 440 x 260 x 44 mm
- Weight: 3.9 kg

## 11 Release history
- 2.0: Initial release.
- 2.2: Added PoE priority levels.
- 2.4: Added the loop detection code NXE-5410 and the fan speed warning.

## 12 Related articles
- KB-0207 Thermal protection and blower or fan module replacement
- KB-0311 Interchangeable parts matrix
- KB-0529 PoE budget planning
- KB-0702 VLAN design for camera isolation
- KB-0912 SFP+ and uplink optics compatibility
