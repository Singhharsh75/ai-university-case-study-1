---
doc_id: nx100-edge-router-manual@3.2
doc_family: nx100-edge-router-manual
version: 3.2
source_type: manual
product: NX-100 Edge Router
access: public
synthetic: true
---
The Nimbus NX-100 is a dual-WAN edge router for branch offices and retail sites. This manual covers installation, configuration, maintenance, troubleshooting and the error codes reported by firmware 3.x. Detailed repair procedures are published as numbered knowledge-base articles (KB) and are referenced where they apply.

## 1 Overview
### 1.1 Intended use
The NX-100 terminates two internet uplinks, routes and firewalls traffic between them and up to four wired LAN segments, and is managed from the Nimbus cloud portal. It is intended for indoor installation in a cabinet or on a desk.

### 1.2 Package contents
- NX-100 Edge Router
- 12 V DC power adapter (PN-1101)
- Rack ears (PN-1330)
- RJ45 console cable (PN-1405)
- Quick start card

## 2 Safety information
### 2.1 General warnings
- Read this manual before installing or servicing the product.
- Installation and service must be done by trained personnel.
- Do not open the housing while the product is connected to mains or PoE power unless a procedure says so.
- Use only parts listed in section 9 or approved in a knowledge-base article.

### 2.2 Electrical safety
- Use only the supplied 12 V adapter (PN-1101). The router draws 18 W typical and 26 W maximum.
- Disconnect the adapter before opening the housing.

### 2.3 Ventilation and operating environment
- Operating temperature 0 to 40 degrees C, humidity 10 to 90 percent non-condensing.
- Keep 10 cm clear on the rear and both sides. Air flows from the front panel to the rear panel.
- Do not install the unit in a closed cabinet without ventilation.

## 3 Hardware description
### 3.1 Ports and connectors
- WAN1 and WAN2: 2.5 GbE RJ45
- LAN1 to LAN4: 1 GbE RJ45
- CONSOLE: RJ45 serial
- USB-C: service port
- RESET: recessed pinhole button
- DC IN: 12 V barrel connector

### 3.2 Status LEDs
- Power: green solid = on, off = no power
- WAN1 / WAN2: green = link, amber = link without internet, off = no link
- Cloud: green = connected to the portal, blinking = connecting
- Status: green = normal, amber = warning, red blinking = fault (the blink count identifies the fault class)

## 4 Installation
### 4.1 Mounting
1. Attach the rack ears (PN-1330) or the rubber feet.
2. Place the unit with the front panel facing the room.
3. Leave the clearance given in section 2.3.
4. Connect WAN1 to the primary modem.

### 4.2 First power-on
1. Connect the 12 V adapter to DC IN.
2. Wait for the Power LED to turn green and the Cloud LED to start blinking.
3. Open the Nimbus portal on a phone and choose Add device.
4. Enter the claim code printed on the bottom label.

## 5 Configuration
### 5.1 Initial setup through the portal
Claim the device with the code on the label. The portal downloads the baseline configuration.
The device reboots once and applies the configuration.

### 5.2 WAN failover
WAN1 is primary and WAN2 is backup by default. Failover starts after 3 failed health checks at 5 second intervals.
To load-balance instead, choose Routing, then Dual WAN, then Balanced.

### 5.3 Firewall zones
Three zones exist: LAN, GUEST and WAN. Traffic from WAN to LAN is blocked by default.
Rules are evaluated top down; the first match wins.

### 5.4 Firmware update
The portal offers an update when a newer release is available. The update takes about 4 minutes and reboots the unit once.
Do not remove power during an update. If an update fails, use the recovery procedure in KB-0644.

### 5.5 Remote access
Remote administration is only available through the portal. Opening the web interface to the internet is not supported.
Hardening guidance is in KB-0733.

## 6 Maintenance
### 6.1 Cleaning
Wipe the housing with a dry cloth. Clean the front air inlet every 6 months with a soft brush.
Environmental guidance is in KB-0840.

### 6.2 Blower module
The blower module (PN-1220) is a wear part rated for 50,000 hours.
Replacement is a service procedure. The complete step-by-step procedure, tools and torque values are in KB-0207.

### 6.3 Configuration backup
The portal keeps the last 10 configuration backups. Download one before any firmware update.

## 7 Troubleshooting
### 7.1 No internet on WAN1
1. Check the WAN1 LED. Amber means link without internet.
2. Restart the modem, then the NX-100.
3. Open Diagnostics in the portal and run the WAN health check.

### 7.2 Device offline in the portal
1. Check that the Cloud LED is green.
2. Confirm that outbound TCP 443 is allowed upstream.
3. Restart the unit.

### 7.3 Unit restarts or powers off by itself
1. Note the Status LED pattern.
2. Read the event log in the portal and look up the error code in section 8.
3. Follow the action given for that code.

### 7.4 Admin account locked
1. The account locks after 5 wrong passwords.
2. Wait 15 minutes, or follow the recovery procedure in KB-0644.

## 8 Error codes
Every error is written to the event log with its code and shown on the status page.
### 8.1 NXE-4102 Thermal protection trip
Indicator: Status LED blinks red 4 times, then the unit powers off.
Meaning: The controller measured an internal temperature above the safe limit and switched the unit off to protect the hardware.
Action: Let the unit cool for 20 minutes and power it on. If the code returns, follow KB-0207.

### 8.2 NXE-4107 Blower speed sensor warning
Indicator: Status LED amber. The unit keeps running.
Meaning: The blower reports a speed below the expected range.
Action: Plan a replacement. See KB-0207.

### 8.3 NXE-3301 WAN link flapping
Indicator: WAN LED toggles between green and off.
Meaning: The uplink lost carrier more than 5 times in 10 minutes.
Action: Replace the cable and check the modem port.

### 8.4 NXE-6110 Certificate expired
Indicator: Cloud LED blinks. The portal shows the device as untrusted.
Meaning: The device certificate passed its expiry date.
Action: Renew the certificate as described in KB-0733.

### 8.5 NXE-6204 Administrator account locked
Indicator: Login page shows 'locked'.
Meaning: Five consecutive wrong passwords were entered.
Action: Wait 15 minutes or follow KB-0644.

## 9 Spare parts and accessories
- PN-1220: Blower module, rear panel, 12 V. Not hot-swappable: power the unit down first
- PN-1101: 12 V DC power adapter. Also used by the NX-P3 accessory kit
- PN-1330: Rack ear kit. Two ears and four screws
- PN-1405: RJ45 console cable. 1.5 m

## 10 Technical specifications
- Routing throughput: 2.4 Gbps
- Maximum sessions: 400,000
- Memory: 4 GB
- Storage: 16 GB eMMC
- Power: 12 V DC, 18 W typical
- Operating temperature: 0 to 40 degrees C
- Dimensions: 230 x 160 x 44 mm
- Weight: 820 g

## 11 Release history
- 3.0: Initial release.
- 3.1: Added WAN failover and the Balanced mode.
- 3.2: Improved thermal management and added the blower speed warning.

## 12 Related articles
- KB-0101 Getting started with the Nimbus portal
- KB-0207 Thermal protection and blower or fan module replacement
- KB-0644 Factory reset and recovery
- KB-0733 Remote access and security hardening
- KB-0840 Cleaning and environmental requirements
