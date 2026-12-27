// Lets dictation see the focused window. Wayland apps can't look at each other, so
// this has to live in the shell. The picture is passed over D-Bus from memory to
// memory: no file, no flash, no sound.
//
// Only processes inside dictation.service are answered. That keeps other apps from
// using it by accident or opportunistically; it can't stop a program running as you
// that is set on it, since that could just as well change dictation itself.
import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Shell from 'gi://Shell';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

const PATH = '/local/dictation/Window';
const UNIT = /\/dictation\.service(\/|$)/m;
const IFACE = `<node><interface name="local.dictation.Window">
  <method name="Focused"><arg type="u" direction="out"/><arg type="s" direction="out"/></method>
  <method name="Capture"><arg type="ay" direction="out"/></method>
  <signal name="FocusChanged"/>
</interface></node>`;

function call(method, params, reply) {
    return new Promise((resolve, reject) => {
        Gio.DBus.session.call('org.freedesktop.DBus', '/org/freedesktop/DBus',
            'org.freedesktop.DBus', method, params, new GLib.VariantType(reply),
            Gio.DBusCallFlags.NONE, 1000, null, (conn, res) => {
                try {
                    resolve(conn.call_finish(res).deepUnpack());
                } catch (e) {
                    reject(e);
                }
            });
    });
}

async function isDictation(sender) {
    const [pid] = await call('GetConnectionUnixProcessID', new GLib.Variant('(s)', [sender]), '(u)');
    const [, bytes] = GLib.file_get_contents(`/proc/${pid}/cgroup`);
    return UNIT.test(new TextDecoder().decode(bytes));
}

function capture(win) {
    // The window's own pixels, so whatever overlaps it isn't in the picture.
    const texture = win?.get_compositor_private()?.paint_to_content(null)?.get_texture();
    if (!texture) // nothing focused, or a new window that hasn't drawn yet
        return new GLib.Bytes([]);
    const buffer = win.get_buffer_rect();
    const frame = win.get_frame_rect();
    const scale = texture.get_width() / buffer.width;
    const px = n => Math.round(n * scale);
    const x = Math.max(0, px(frame.x - buffer.x));
    const y = Math.max(0, px(frame.y - buffer.y));
    const stream = Gio.MemoryOutputStream.new_resizable();
    return new Promise((resolve, reject) => {
        Shell.Screenshot.composite_to_stream(texture, x, y,
            Math.min(px(frame.width), texture.get_width() - x),
            Math.min(px(frame.height), texture.get_height() - y),
            1, null, 0, 0, 1, stream, (_o, res) => {
                try {
                    Shell.Screenshot.composite_to_stream_finish(res);
                    stream.close(null);
                    resolve(stream.steal_as_bytes());
                } catch (e) {
                    reject(e);
                }
            });
    });
}

export default class DictationWindow extends Extension {
    enable() {
        this._dbus = Gio.DBusExportedObject.wrapJSObject(IFACE, this);
        this._dbus.export(Gio.DBus.session, PATH);
        global.display.connectObject('notify::focus-window',
            () => this._dbus.emit_signal('FocusChanged', null), this);
    }

    disable() {
        global.display.disconnectObject(this);
        this._dbus.unexport();
        this._dbus = null;
    }

    FocusedAsync(params, invocation) {
        this._answer(invocation, () => {
            const win = global.display.focus_window;
            return new GLib.Variant('(us)', [Math.max(0, win?.get_pid() ?? 0), win?.get_wm_class() ?? '']);
        });
    }

    CaptureAsync(params, invocation) {
        this._answer(invocation, async () => {
            const png = await capture(global.display.focus_window);
            return GLib.Variant.new_tuple([
                GLib.Variant.new_from_bytes(new GLib.VariantType('ay'), png, true)]);
        });
    }

    async _answer(invocation, reply) {
        try {
            if (!await isDictation(invocation.get_sender())) {
                invocation.return_dbus_error('org.freedesktop.DBus.Error.AccessDenied', 'only for dictation');
                return;
            }
            invocation.return_value(await reply());
        } catch (e) {
            invocation.return_dbus_error('org.freedesktop.DBus.Error.Failed', `${e.message ?? e}`);
        }
    }
}
