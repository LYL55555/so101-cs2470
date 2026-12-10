"""Enumerate AVFoundation cameras in the current process, matching OpenCV order.

Uses public Objective-C/AVFoundation APIs through ctypes; no camera is opened.
"""
import ctypes
import json
import sys
import re


def resolve_camera_bindings(bindings, devices):
    """Resolve configured UIDs and optional unique USB model matches."""
    resolved = {}
    for key, binding in bindings.items():
        uid = binding['unique_id']
        candidates = [d for d in devices if d['unique_id'] == uid]
        model = binding.get('usb_model_name')
        suffix = binding.get('usb_model_suffix', '').lower()
        if not candidates and model and re.fullmatch(r'[0-9a-f]{8}', suffix) and uid.lower().endswith(suffix):
            candidates = [d for d in devices if d['name'] == model
                          and re.fullmatch(r'0x[0-9a-fA-F]+', d['unique_id'])
                          and d['unique_id'].lower().endswith(suffix)]
        if len(candidates) != 1:
            raise RuntimeError(f'{key}/{binding["role"]}: camera missing or ambiguous: {uid}')
        resolved[key] = {**candidates[0], 'role': binding['role'],
                         'configured_unique_id': uid,
                         'usb_port_rebound': candidates[0]['unique_id'] != uid}
    if len({d['index'] for d in resolved.values()}) != len(resolved):
        raise RuntimeError('Camera roles resolve to the same device')
    return resolved


def opencv_device_order(devices):
    # OpenCV 4.13 cap_avfoundation_mac.mm sorts AVCaptureDevice.uniqueID:
    # https://github.com/opencv/opencv/blob/4.13.0/modules/videoio/src/cap_avfoundation_mac.mm
    return [{**device, 'index': index}
            for index, device in enumerate(sorted(devices, key=lambda item: item['unique_id']))]


def camera_devices():
    if sys.platform != 'darwin':
        raise RuntimeError('AVFoundation camera enumeration requires macOS')
    ctypes.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation')
    avf = ctypes.CDLL('/System/Library/Frameworks/AVFoundation.framework/AVFoundation')
    objc = ctypes.CDLL('/usr/lib/libobjc.A.dylib')
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value

    def send(receiver, selector, result=ctypes.c_void_p, extra=(), values=()):
        function = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *extra)(address)
        return function(receiver, objc.sel_registerName(selector.encode()), *values)

    pool = send(objc.objc_getClass(b'NSAutoreleasePool'), 'new')
    try:
        cls = objc.objc_getClass(b'AVCaptureDevice')
        arrays = []
        for symbol in ('AVMediaTypeVideo', 'AVMediaTypeMuxed'):
            media_type = ctypes.c_void_p.in_dll(avf, symbol).value
            arrays.append(send(cls, 'devicesWithMediaType:', extra=(ctypes.c_void_p,), values=(media_type,)))
        devices = send(arrays[0], 'arrayByAddingObjectsFromArray:',
                       extra=(ctypes.c_void_p,), values=(arrays[1],))
        count = send(devices, 'count', ctypes.c_ulong)
        result = []
        for index in range(count):
            device = send(devices, 'objectAtIndex:', extra=(ctypes.c_ulong,), values=(index,))
            def string(selector):
                value = send(device, selector)
                data = send(value, 'UTF8String', ctypes.c_char_p)
                return data.decode('utf-8') if data else ''
            result.append({'index': index, 'name': string('localizedName'), 'unique_id': string('uniqueID')})
        return opencv_device_order(result)
    finally:
        send(pool, 'drain', None)


if __name__ == '__main__':
    print(json.dumps(camera_devices(), ensure_ascii=False, indent=2))
