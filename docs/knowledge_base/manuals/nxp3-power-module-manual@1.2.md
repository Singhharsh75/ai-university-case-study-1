---
doc_id: nxp3-power-module-manual@1.2
doc_family: nxp3-power-module-manual
version: 1.2
source_type: manual
product: NX-P3 Power Module
access: public
synthetic: true
---
The Nimbus NX-P3 is a 600 VA line-interactive power module that keeps the NX-100 and NX-200 running during short power cuts. This manual covers installation, maintenance, troubleshooting and error codes. Sizing guidance is published in KB-0601.

## 1 Overview
### 1.1 Intended use
The NX-P3 provides battery backup for network equipment in a cabinet or on a shelf. It is not intended for servers or motors.

### 1.2 Package contents
- NX-P3 Power Module
- Battery pack (PN-4100)
- Two IEC output cables
- Quick start card

## 2 Safety information
### 2.1 General warnings
- Read this manual before installing or servicing the product.
- Installation and service must be done by trained personnel.
- Do not open the housing while the product is connected to mains or PoE power unless a procedure says so.
- Use only parts listed in section 9 or approved in a knowledge-base article.

### 2.2 Electrical safety
- Output rating 600 VA / 360 W.
- Do not connect laser printers or heaters.
- The battery pack contains lead-acid cells; recycle according to local rules.

### 2.3 Ventilation and operating environment
- Operating temperature 0 to 40 degrees C.
- Keep 10 cm clear around the vents.

## 3 Hardware description
### 3.1 Ports and connectors
- Input: IEC C14
- Outputs: 4 x IEC C13
- USB-B: monitoring

### 3.2 Status LEDs
- Mains: green = input power present
- Battery: green = charged, amber = discharging, red = replace battery
- Overload: red = output above rating

## 4 Installation
### 4.1 Mounting
1. Place the module on a flat shelf or in the cabinet floor.
2. Fit the battery pack (PN-4100) and close the cover.

### 4.2 First power-on
1. Connect the input cable.
2. Charge for 8 hours before first use.
3. Connect the NX-100 and NX-200 to the outputs.

## 5 Configuration
### 5.1 Monitoring
Connect the USB cable to the NX-100 service port to see battery state in the Nimbus portal.

### 5.2 Runtime
Runtime depends on the connected load. Use the sizing tables in KB-0601.

## 6 Maintenance
### 6.1 Battery replacement
Replace the battery pack (PN-4100) every 3 to 4 years or when the Battery LED is red.

### 6.2 Self-test
The module runs a self-test every 14 days.

## 7 Troubleshooting
### 7.1 Module beeps every 30 seconds
1. The module is running on battery.
2. Check the mains input.

### 7.2 Runtime is shorter than expected
1. Check the connected load.
2. Replace an old battery pack.

## 8 Error codes
Every error is written to the event log with its code and shown on the status page.
### 8.1 NXE-8101 Battery degraded
Indicator: Battery LED red.
Meaning: The battery capacity is below 60 percent.
Action: Replace the battery pack PN-4100.

### 8.2 NXE-8205 Output overload
Indicator: Overload LED red and a continuous beep.
Meaning: The connected load is above 360 W.
Action: Remove load. See KB-0601.

## 9 Spare parts and accessories
- PN-4100: Battery pack, 12 V 9 Ah x 2. Replace as a pair
- PN-1101: 12 V DC adapter. Accessory kit shared with the NX-100

## 10 Technical specifications
- Capacity: 600 VA / 360 W
- Typical runtime at 40 W: 55 minutes
- Recharge time: 8 hours
- Dimensions: 300 x 100 x 160 mm
- Weight: 5.2 kg

## 11 Release history
- 1.0: Initial release.
- 1.2: Added USB monitoring in the portal.

## 12 Related articles
- KB-0601 UPS sizing and runtime
- KB-0529 PoE budget planning
