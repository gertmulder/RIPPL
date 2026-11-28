"""
Simple GUI to set up the RIPPL user settings (accounts and data folders).

Run from the command line:
> python user_setup.py

Existing values are loaded from rippl/user_settings.json. Use 'Check' to validate an account online,
and 'Save' to write everything back to the json file.
"""

import os
import re
import sys
import json
import subprocess
import logging
import threading
import webbrowser
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

logging.getLogger().setLevel(logging.INFO)

# Make sure the rippl package can be imported when running this file directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rippl.user_settings import UserSettings

# (account name, fields, registration link, validation method of UserSettings)
ACCOUNTS = [
    ('Copernicus', ['username', 'password'], 'https://dataspace.copernicus.eu/', 'add_copernicus_settings'),
    ('EarthData', ['username', 'password'], 'https://urs.earthdata.nasa.gov//users/new', 'add_earthdata_settings'),
    ('OpenTopography', ['api_key'], 'https://portal.opentopography.org/', 'add_opentopography_settings'),
    ('DLR', ['username', 'password'], 'https://sso.eoc.dlr.de/tdm90/selfservice/public/newuser', 'add_DLR_settings'),
    ('Satellietdataportaal', ['username', 'password'], 'https://www.satellietdataportaal.nl/registreren',
     'add_satellietdataportaal_settings'),
    ('CDS', ['api_key'], 'https://cds.climate.copernicus.eu/user/register', 'add_ecmwf_settings'),
]

PATHS = ['radar_database', 'radar_data_stacks', 'DEM_database', 'orbit_database', 'NWP_model_database',
         'GIS_database']

# Explanations shown under the info buttons (same text as in user_setup.ipynb).
HELP = {
    'Copernicus': """\
Create an account for the Copernicus Data Space Ecosystem, which is used to search and download Sentinel-1 data:
https://dataspace.copernicus.eu/

Sometimes the server is offline and the account cannot be verified. In that case you can skip this account and use \
the EarthData account instead, but be aware that you cannot use the Copernicus hub then. New accounts can take up to \
a week before they work with the API, see:
https://documentation.dataspace.copernicus.eu/APIs/Token.html""",

    'EarthData': """\
The EarthData account gives you access to the Alaska Satellite Facility (ASF). This is used to download NISAR SLC \
data, and as a Sentinel-1 mirror server, which can be used as a backup for the Copernicus hub. Create your account \
using this link:
https://urs.earthdata.nasa.gov//users/new

Then go to the ASF website and log in:
https://search.asf.alaska.edu

It will ask you to add some details to your account and agree with the license. This makes your account complete.""",

    'OpenTopography': """\
An OpenTopography API key is used to download SRTM DEM data (1 and 3 arc-second).

1) Register / log in on the OpenTopography portal: https://portal.opentopography.org/
2) Open MyOpenTopo and request an API key
3) API docs: https://portal.opentopography.org/apidocs/#/Public/getGlobalDem""",

    'DLR': """\
This account is only needed when you work with regions above 60 degrees North or below 60 degrees South, as these \
areas do not have SRTM coverage. There are two datasets that require two different accounts:

30 meter DEM (TDM30): https://sso.eoc.dlr.de/tdm30-edited/selfservice/public/newuser
90 meter DEM (TDM90): https://sso.eoc.dlr.de/tdm90/selfservice/public/newuser""",

    'Satellietdataportaal': """\
The Dutch Satellietdataportaal is used to search and download RADARSAT-2 data over the Netherlands via the STAC API \
and FTP. Register at:
https://www.satellietdataportaal.nl/registreren

Radar access requires an additional approval request in the portal \
(FILTEREN > 20m Radarsat-2 > Toegang aanvragen). API documentation:
https://api.satellietdataportaal.nl/v2/stac/docs""",

    'CDS': """\
The Climate Data Store is used to download ERA5 (worldwide) and CERRA (Europe) NWP model data. Create an account here:
https://cds.climate.copernicus.eu/user/register

The API key can be found at https://cds.climate.copernicus.eu/ by clicking on your account name in the upper right \
corner. Downloads are done with the cdsapi package, see:
https://cds.climate.copernicus.eu/api-how-to""",

    'folders': """\
RIPPL needs folders to store:
1) The downloaded SAR data (radar_database)
2) The processed data stacks (radar_data_stacks)
3) The downloaded DEM data (DEM_database)
4) The orbit files, used for an exact geolocation of the satellite overpass (orbit_database)
5) The NWP model data (NWP_model_database) and GIS data (GIS_database)

Or define one main folder, and all other folders are set inside it automatically.
Be sure that you have around 50 GB of disk space free to do the processing!

After saving, the window offers to download the EGM96 geoid, which is needed before DEM data can be used.""",

    'snaphu': """\
snaphu is used for phase unwrapping. If you are not planning on doing any unwrapping this is not needed.

Linux: apt-get install snaphu (add sudo in front if needed)
Windows: use the prebuilt version from the ESA SNAP software: http://step.esa.int/main/third-party-plugins-2/snaphu/
macOS: build it yourself, see https://forum.step.esa.int/t/installing-snaphu-on-macbook/10969

Source code: https://web.stanford.edu/group/radar/softwareandlinks/sw/snaphu/

Make sure that the program is in your system path, or select the executable above.""",
}


class UserSetupGUI(object):

    def __init__(self, root):
        self.root = root
        self.settings = UserSettings()
        root.title('RIPPL user setup')

        self.account_vars = {}
        self.secret_entries = []
        self.status_labels = {}
        self.path_vars = {}

        self.build_accounts(ttk.LabelFrame(root, text='Accounts', padding=8))
        self.build_paths(ttk.LabelFrame(root, text='Folders', padding=8))

        buttons = ttk.Frame(root, padding=8)
        buttons.grid(row=2, column=0, sticky='e')
        ttk.Button(buttons, text='Save', command=self.save).pack(side='left', padx=4)
        ttk.Button(buttons, text='Close', command=self.close).pack(side='left', padx=4)
        root.protocol('WM_DELETE_WINDOW', self.close)

    def close(self):
        # Only stop the event loop here. The window is destroyed after mainloop() returns (see run()), which
        # prevents the window from hanging on macOS / in Jupyter.
        self.root.quit()

    # ---------------------------------------------------------------- accounts
    def build_accounts(self, frame):
        frame.grid(row=0, column=0, sticky='ew', padx=8, pady=4)
        for col, header in enumerate(['Account', 'Username', 'Password / API key']):
            ttk.Label(frame, text=header, font=('TkDefaultFont', 10, 'bold')).grid(row=0, column=col, sticky='w')

        self.show_passwords = tk.BooleanVar(value=False)
        accounts = self.settings.settings['accounts']
        # Every account uses two grid rows: the input line and a (hidden) information line below it.
        for i, (name, fields, link, _) in enumerate(ACCOUNTS):
            row = 2 * i + 1
            values = accounts.setdefault(name, {})

            label = ttk.Label(frame, text=name, foreground='blue', cursor='hand2')
            label.grid(row=row, column=0, sticky='w', padx=(0, 8))
            label.bind('<Button-1>', lambda e, url=link: webbrowser.open(url))

            vars_ = {}
            if 'username' in fields:
                vars_['username'] = tk.StringVar(value=values.get('username') or '')
                ttk.Entry(frame, textvariable=vars_['username'], width=28).grid(row=row, column=1, padx=2, pady=2)

            secret = 'password' if 'password' in fields else 'api_key'
            vars_[secret] = tk.StringVar(value=values.get(secret) or '')
            entry = ttk.Entry(frame, textvariable=vars_[secret], width=36, show='*')
            entry.grid(row=row, column=2, padx=2, pady=2)
            self.secret_entries.append(entry)

            # Hover over the eye to show this password only.
            eye = self.make_eye_icon(frame)
            eye.grid(row=row, column=3, padx=(2, 6))
            eye.bind('<Enter>', lambda e, en=entry: en.configure(show=''))
            eye.bind('<Leave>', lambda e, en=entry: en.configure(show='' if self.show_passwords.get() else '*'))

            ttk.Button(frame, text='Check', command=lambda n=name: self.check_account(n)).grid(row=row, column=4)
            self.status_labels[name] = ttk.Label(frame, text='', width=3)
            self.status_labels[name].grid(row=row, column=5)
            self.add_info(frame, row, 6, name, columnspan=6)
            self.account_vars[name] = vars_

        last = 2 * len(ACCOUNTS) + 1
        ttk.Checkbutton(frame, text='Show all passwords', variable=self.show_passwords,
                        command=self.toggle_passwords).grid(row=last, column=2, sticky='w', pady=(6, 0))
        ttk.Label(frame, text='Click an account name to open its registration page.',
                  foreground='grey').grid(row=last, column=0, columnspan=2, sticky='w', pady=(6, 0))

    @staticmethod
    def make_eye_icon(frame):
        """ Small grey eye drawn on a canvas (emoji eyes are always coloured). """
        background = ttk.Style().lookup('TLabelframe', 'background') or frame.winfo_toplevel().cget('bg')
        eye = tk.Canvas(frame, width=20, height=14, highlightthickness=0, background=background, cursor='hand2')
        eye.create_polygon(1, 7, 10, 1, 19, 7, 10, 13, smooth=True, outline='grey', fill='', width=1.5)
        eye.create_oval(7, 4, 13, 10, outline='grey', fill='grey')
        return eye

    def toggle_passwords(self):
        show = '' if self.show_passwords.get() else '*'
        for entry in self.secret_entries:
            entry.configure(show=show)

    def check_account(self, name):
        _, fields, _, method = next(a for a in ACCOUNTS if a[0] == name)
        args = [self.account_vars[name][f].get().strip() for f in fields]
        label = self.status_labels[name]
        label.configure(text='...', foreground='black')

        result = []

        def run():
            try:
                result.append(bool(getattr(self.settings, method)(*args)))
            except Exception as e:
                logging.warning(str(e))
                result.append(False)

        def wait_for_result():
            # Tk may only be used from the main thread, so poll for the result of the check thread.
            if not result:
                self.root.after(200, wait_for_result)
            elif label.winfo_exists():
                ok = result[0]
                label.configure(text='✓' if ok else '✗', foreground='green' if ok else 'red')

        threading.Thread(target=run, daemon=True).start()
        wait_for_result()

    # ------------------------------------------------------------------- paths
    def build_paths(self, frame):
        frame.grid(row=1, column=0, sticky='ew', padx=8, pady=4)
        frame.columnconfigure(1, weight=1)
        paths = self.settings.settings['paths']

        # The folder notes are always shown above the folder list.
        self.make_help_text(frame, 'folders').grid(row=0, column=0, columnspan=4, sticky='ew', pady=(0, 6))

        rows = [('main_folder', 'Main folder (optional)')] + [(p, p) for p in PATHS] + [('snaphu', 'snaphu executable')]
        for i, (key, text) in enumerate(rows):
            row = 2 * i + 1
            ttk.Label(frame, text=text).grid(row=row, column=0, sticky='w', padx=(0, 8))
            self.path_vars[key] = tk.StringVar(value=paths.get(key) or '')
            ttk.Entry(frame, textvariable=self.path_vars[key], width=60).grid(row=row, column=1, sticky='ew', pady=2)
            ttk.Button(frame, text='Browse', command=lambda k=key: self.browse(k)).grid(row=row, column=2, padx=2)

        # Check button for snaphu, and info button that expands below it.
        snaphu_row = 2 * len(rows) - 1
        ttk.Button(frame, text='Check', command=self.check_snaphu).grid(row=snaphu_row, column=3)
        self.status_labels['snaphu'] = ttk.Label(frame, text='', width=3)
        self.status_labels['snaphu'].grid(row=snaphu_row, column=4)
        self.add_info(frame, snaphu_row, 5, 'snaphu', columnspan=6)

        # Create the data folders. Existing folders are kept as they are.
        ttk.Button(frame, text='Create folders', command=self.create_folders).grid(
            row=snaphu_row + 2, column=1, sticky='w', pady=(6, 0))

        # Show the current main folder if all data folders use the default names inside one parent folder.
        parents = {os.path.dirname(v) for v in (paths.get(p) for p in PATHS) if v}
        if len(parents) == 1 and all(paths.get(p) == os.path.join(*parents, p) for p in PATHS):
            self.path_vars['main_folder'].set(parents.pop())
        self.path_vars['main_folder'].trace_add('write', lambda *args: self.update_from_main_folder())

    def check_snaphu(self):
        ok = self.settings.add_snaphu_path(self.path_vars['snaphu'].get().strip())
        self.status_labels['snaphu'].configure(text='✓' if ok else '✗', foreground='green' if ok else 'red')

    def folder_values(self):
        return {k: self.path_vars[k].get().strip() for k in ['main_folder'] + PATHS}

    def create_folders(self, show_done=True):
        """ Create the data folders (and their sensor subfolders) using UserSettings. Existing folders and their
        content are not touched. """
        folders = self.folder_values()
        if not self.settings.save_data_database(**folders):
            messagebox.showerror('RIPPL user setup', 'Could not create the folders. Fill in a main folder, or all data '
                                 'folders, and check that their parent folders exist.')
            return False
        for key in PATHS:
            self.path_vars[key].set(self.settings.settings['paths'][key])
        if show_done:
            messagebox.showinfo('RIPPL user setup', 'All data folders are available. Existing folders were kept.')
        return True

    def update_from_main_folder(self):
        main_folder = self.path_vars['main_folder'].get().strip()
        if main_folder:
            for key in PATHS:
                self.path_vars[key].set(os.path.join(main_folder, key))

    # -------------------------------------------------------------------- help
    def add_info(self, frame, row, column, key, columnspan):
        """ Info button at (row, column) that expands the explanation in the line below it. """
        text = self.make_help_text(frame, key)

        def toggle():
            if text.winfo_ismapped():
                text.grid_remove()
            else:
                text.grid(row=row + 1, column=0, columnspan=columnspan, sticky='ew', pady=(0, 6))

        ttk.Button(frame, text='ⓘ', width=2, command=toggle).grid(row=row, column=column, padx=(4, 0))

    def make_help_text(self, frame, key):
        """ Read-only text widget with the explanation for key and clickable links. """
        content = HELP[key]
        width = 110
        height = sum(max(1, -(-len(line) // width)) for line in content.split('\n'))
        text = tk.Text(frame, width=width, height=height, wrap='word', relief='flat', foreground='#444444',
                       background=self.root.cget('bg'), highlightthickness=0)
        text.insert('1.0', content)
        text.tag_configure('link', foreground='blue', underline=True)
        for match in re.finditer(r'https?://\S+', content):
            text.tag_add('link', '1.0+%dc' % match.start(), '1.0+%dc' % match.end())
        text.tag_bind('link', '<Button-1>', lambda e: self.open_link(text, e))
        text.tag_bind('link', '<Enter>', lambda e: text.configure(cursor='hand2'))
        text.tag_bind('link', '<Leave>', lambda e: text.configure(cursor=''))
        text.configure(state='disabled')
        return text

    @staticmethod
    def open_link(text, event):
        start, end = text.tag_prevrange('link', text.index('@%d,%d +1c' % (event.x, event.y)))
        webbrowser.open(text.get(start, end))

    def browse(self, key):
        if key == 'snaphu':
            path = filedialog.askopenfilename(title='Select snaphu executable')
        else:
            path = filedialog.askdirectory(title='Select ' + key)
        if path:
            self.path_vars[key].set(path)

    # -------------------------------------------------------------------- save
    def save(self):
        accounts = self.settings.settings['accounts']
        for name, vars_ in self.account_vars.items():
            for field, var in vars_.items():
                accounts[name][field] = var.get().strip() or None
        if accounts['CDS'].get('api_key'):
            accounts['CDS']['enabled'] = True

        for key in PATHS:
            self.settings.settings['paths'][key] = self.path_vars[key].get().strip()
        missing = [key for key in PATHS if not os.path.isdir(self.settings.settings['paths'][key])]
        if missing and messagebox.askyesno('RIPPL user setup', 'These folders do not exist yet:\n' +
                                           '\n'.join(missing) + '\n\nCreate them now?'):
            if not self.create_folders(show_done=False):
                return

        self.settings.settings['paths']['snaphu'] = self.path_vars['snaphu'].get().strip() or None
        self.settings.save_settings()

        # The EGM96 geoid is needed before DEMs can be processed.
        dem_folder = self.settings.settings['paths'].get('DEM_database')
        geoid_file = os.path.join(dem_folder, 'geoid', 'egm96.dat') if dem_folder else ''
        if geoid_file and not os.path.exists(geoid_file) and \
                messagebox.askyesno('RIPPL user setup', 'Settings saved. Download the EGM96 geoid now?'):
            from rippl.external_dems.geoid import GeoidInterp
            GeoidInterp.create_geoid(egm_96_file=geoid_file)

        messagebox.showinfo('RIPPL user setup', 'Settings saved to\n' + self.settings.settings_path)


def screen_areas():
    """ Usable area (x, y, width, height) of every monitor in Tk coordinates. Only available on macOS. """
    if sys.platform != 'darwin':
        return []
    script = ('ObjC.import("AppKit"); JSON.stringify(ObjC.unwrap($.NSScreen.screens).map(s => '
              '[s.frame.size.height, s.visibleFrame.origin.x, s.visibleFrame.origin.y, '
              's.visibleFrame.size.width, s.visibleFrame.size.height]))')
    try:
        out = subprocess.run(['osascript', '-l', 'JavaScript', '-e', script], capture_output=True, text=True,
                             timeout=5).stdout
        screens = json.loads(out)
    except Exception:
        return []
    # macOS measures from the bottom left of the main (first) screen with y upwards, Tk from the top left.
    main_height = screens[0][0]
    return [(x, main_height - (y + h), w, h) for _, x, y, w, h in screens]


def place_on_pointer_screen(root):
    """ Open the window on the monitor with the mouse pointer, which is where the notebook / terminal was used to
    start it. """
    root.update_idletasks()
    width, height = root.winfo_reqwidth(), root.winfo_reqheight()
    px, py = root.winfo_pointerxy()

    area = next((a for a in screen_areas() if a[0] <= px < a[0] + a[2] and a[1] <= py < a[1] + a[3]), None)
    if area:
        sx, sy, sw, sh = area
        x = sx + max(0, (sw - width) // 2)
        y = sy + max(0, (sh - height) // 2)
    else:
        # Monitor sizes unknown: center the window around the pointer.
        x, y = max(0, px - width // 2), max(0, py - height // 2)
    root.geometry('+%d+%d' % (x, y))

    # Bring the window in front of the browser / IDE.
    root.lift()
    root.attributes('-topmost', True)
    root.after(300, lambda: root.attributes('-topmost', False))
    root.focus_force()


def run():
    """ Open the setup window and wait until it is closed. """
    root = tk.Tk()
    root.withdraw()
    UserSetupGUI(root)
    place_on_pointer_screen(root)
    root.deiconify()
    root.mainloop()
    root.destroy()
    root.update()


if __name__ == '__main__':
    run()
