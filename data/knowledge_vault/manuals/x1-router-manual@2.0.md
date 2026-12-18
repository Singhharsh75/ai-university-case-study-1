---
doc_id: x1-router-manual@2.0
doc_family: x1-router-manual
version: 2.0
source_type: manual
product: X1 router
access: public
synthetic: true
---
The X1 router is a dual-band Wi-Fi 6 router for homes and small offices. This manual covers setup, daily use, troubleshooting and error codes for firmware generations 1.x and 2.x.

## Safety and compliance
- Read all safety information before using the product.
- Do not open the case. There are no user-serviceable parts inside.
- Keep the product away from water, heat sources and direct sunlight unless the specifications say otherwise.
- Use only the supplied power adapter or a certified replacement.
- This product complies with CE, FCC and RoHS requirements.

## What is in the box
- X1 router
- 12V power adapter
- Ethernet cable (1.5 m)
- Quick start card
- Wall-mount template

## Getting started
1. Place the router in a central, open location away from microwaves and cordless phones.
2. Connect the power adapter and wait for the Power light to turn solid white.
3. Connect the WAN port to your modem with the Ethernet cable.
4. Wait for the WAN light to turn solid blue. This can take up to two minutes.
5. On your phone, join the Wi-Fi network printed on the label on the bottom of the router.
6. Open the admin page at 192.168.8.1 and choose Start setup.
7. Create an admin password of at least 12 characters and a Wi-Fi name of your choice.
8. Choose Apply. The router restarts and the setup is complete.

## Indicators
- Power: white solid = on, white blinking = starting up, off = no power.
- WAN: blue solid = internet reachable, amber = cable connected but no internet, off = no link.
- Wi-Fi 2.4G: green = broadcasting, off = radio disabled.
- Wi-Fi 5G: green = broadcasting, off = radio disabled.

## Features
### Guest network
Create a separate guest Wi-Fi from Admin > Wi-Fi > Guest. Guests cannot see devices on your main network. Guest access can be limited to 1, 4 or 24 hours.

### Parental controls
Assign devices to a profile under Admin > Family. Set daily time limits and bedtime schedules. Blocked categories include gambling and adult content.

### Quality of service
Admin > Traffic lets you prioritise gaming, video calls or streaming. Prioritised devices get bandwidth first when the connection is busy.

## Care and maintenance
- Keep the vents clear. Do not stack objects on the router.
- Clean the exterior with a dry, soft cloth. Do not use liquid cleaners.
- Restart the router once a month from Admin > System > Restart to keep it responsive.

## Resetting the X1 router
1. Hold the reset button for 15 seconds.
2. Wait for the status light to blink green.
3. Release the button and wait three minutes for the router to restart.

## Troubleshooting
### Problem: Wi-Fi keeps dropping
1. Move the router away from metal objects, mirrors and thick walls.
2. Open Admin > Wi-Fi and set the 2.4G channel to 1, 6 or 11 instead of Auto.
3. Update the firmware from Admin > System > Firmware.
4. If drops continue, run a factory reset and set the router up again.

### Problem: No internet but Wi-Fi works
1. Check the WAN light. If it is amber, restart your modem first.
2. Unplug the router for 30 seconds, then plug it in again.
3. Open Admin > Internet and choose Renew lease.
4. Call your internet provider if the modem also shows no link.

### Problem: Cannot open the admin page
1. Make sure your phone or laptop is connected to the router, not mobile data.
2. Type 192.168.8.1 directly into the address bar. Do not search for it.
3. Clear the browser cache or try a private window.
4. If the page still fails, reset the router.

### Problem: Slow speeds on 5G band
1. Stay within 10 metres and avoid walls between you and the router.
2. Disconnect devices you are not using.
3. Run a speed test while connected by Ethernet to rule out the router.
4. Enable QoS and prioritise the device you care about.

## Error codes
Error E-1042 means the firmware image is corrupt. Reflash the firmware from the support portal.
Error E-1077 means the WAN port has no link. Check the cable and the modem.
Error E-2001 means DHCP lease failed. Restart the modem and renew the lease from Admin > Internet.
Error E-2015 means DNS lookups are timing out. Set DNS to 1.1.1.1 and 9.9.9.9 under Admin > Internet.
Error E-3003 means the router is overheating. Move it to a ventilated spot and check the vents.
Error E-4120 means the admin account is locked after five wrong passwords. Wait 15 minutes or reset the router.

## Technical specifications
- Wi-Fi standard: Wi-Fi 6 (802.11ax) dual band
- Maximum speed: AX3000 (574 + 2402 Mbps)
- Ports: 1 x WAN gigabit, 4 x LAN gigabit
- Power: 12V DC, 2A
- Operating temperature: 0 to 40 degrees C
- Dimensions: 230 x 160 x 45 mm
- Weight: 420 g

## Firmware and release notes
Version 1.0: Initial release. Added guest network and parental controls.
Version 2.0: Added WAN link diagnostics and error E-1077. Reset hold time increased to 15 seconds to prevent accidental resets. Wi-Fi roaming improvements. Firmware 3.2 fixes periodic 2.4G disconnects.

## Warranty and support
This product has a 2-year limited warranty. See the warranty article in the knowledge base. For help, use chat or phone support from the support portal.
