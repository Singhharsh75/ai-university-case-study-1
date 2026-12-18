---
doc_id: nxc5-camera-manual@1.8
doc_family: nxc5-camera-manual
version: 1.8
source_type: manual
product: NX-C5 Camera
access: public
synthetic: true
---
The Nimbus NX-C5 is a 4 megapixel outdoor network camera with infrared night vision and local microSD storage. This manual covers installation, configuration, maintenance, troubleshooting and the error codes of firmware 3.x. Longer procedures are published as KB articles.

## 1 Overview
### 1.1 Intended use
The NX-C5 streams video to the Nimbus portal and to local recorders, and stores a rolling buffer on a microSD card. It is powered through PoE and is rated for outdoor use.

### 1.2 Package contents
- NX-C5 Camera
- Mounting bracket (PN-3402)
- Sunshield (PN-3301)
- Weatherproof RJ45 gland
- Quick start card

## 2 Safety information
### 2.1 General warnings
- Read this manual before installing or servicing the product.
- Installation and service must be done by trained personnel.
- Do not open the housing while the product is connected to mains or PoE power unless a procedure says so.
- Use only parts listed in section 9 or approved in a knowledge-base article.

### 2.2 Electrical safety
- The camera uses 802.3at PoE and draws 12.9 W maximum with the infrared illuminator on.
- Do not power the camera from a source above 57 V.

### 2.3 Ventilation and operating environment
- Operating temperature minus 30 to 50 degrees C.
- The housing is rated IP67. Fit the weatherproof gland before applying power.

## 3 Hardware description
### 3.1 Ports and connectors
- LAN: 1 GbE RJ45 with PoE input
- MicroSD slot (up to 256 GB)
- RESET: recessed pinhole button

### 3.2 Status LEDs
- Status LED: green = streaming, blue = starting, amber = warning, red = fault
- The infrared illuminator turns on automatically in low light.

## 4 Installation
### 4.1 Mounting
1. Mark the drill holes with the bracket (PN-3402).
2. Fix the bracket and attach the camera.
3. Fit the sunshield (PN-3301).
4. Route the cable through the gland and tighten it.

### 4.2 First power-on
1. Connect the camera to a PoE port.
2. Wait for the Status LED to turn blue, then green.
3. Claim the camera in the Nimbus portal.

## 5 Configuration
### 5.1 Stream profiles
Three profiles are available: High (4 MP, 15 fps), Balanced (1080p, 15 fps) and Low (720p, 10 fps).
The portal uses Balanced by default.

### 5.2 Recording schedule
Recording to the microSD card can be continuous, motion-triggered or scheduled.
Schedules are created under Camera, then Recording.

### 5.3 Night vision
Night mode switches automatically. Disable the illuminator if reflections from a nearby window disturb the image.

### 5.4 Firmware update
Updates are offered in the portal. The camera restarts once and is offline for about 2 minutes.
Release notes are published as KB articles.

## 6 Maintenance
### 6.1 Lens and window cleaning
Clean the lens window with a soft cloth and water. Do not use solvents.

### 6.2 Storage housekeeping
The camera maintains the microSD card automatically. Scheduling behaviour is described in KB-0412.

### 6.3 Replacing the sunshield
Order PN-3301 and fit it with the two clips.

## 7 Troubleshooting
### 7.1 Image is blurry at night
1. Clean the lens window.
2. Check for spider webs in front of the illuminator.
3. Reduce the illuminator strength.

### 7.2 Camera offline
1. Check the PoE port on the switch.
2. Check the Status LED.
3. Read the event log.

## 8 Error codes
Every error is written to the event log with its code and shown on the status page.
### 8.1 NXE-7001 Storage card error
Indicator: Status LED amber. Recording to the card stops.
Meaning: The microSD card is missing, full or unreadable.
Action: Reinsert or replace the card.

### 8.2 NXE-7105 Lens heater fault
Indicator: Status LED amber in cold weather.
Meaning: The lens heater current is outside range.
Action: Contact support with the serial number.

### 8.3 NXE-6110 Certificate expired
Indicator: The portal shows the camera as untrusted.
Meaning: The device certificate passed its expiry date.
Action: Renew it as described in KB-0733.

## 9 Spare parts and accessories
- PN-3301: Sunshield. Two clips
- PN-3402: Mounting bracket. Wall and pole
- PN-3510: IR window kit. Replacement window and seal

## 10 Technical specifications
- Sensor: 4 MP CMOS
- Lens: 2.8 mm, 105 degree field of view
- Infrared range: 30 m
- PoE: 802.3at, 12.9 W maximum
- Storage: microSD up to 256 GB
- Protection: IP67
- Dimensions: Diameter 92 mm, length 168 mm
- Weight: 540 g

## 11 Release history
- 1.0: Initial release.
- 1.5: Added motion-triggered recording.
- 1.8: Added the lens heater diagnostics.

## 12 Related articles
- KB-0412 Streams interrupted at night after updating to 3.2.x
- KB-0518 Firmware 3.3.0 release notes
- KB-0529 PoE budget planning
- KB-0702 VLAN design for camera isolation
