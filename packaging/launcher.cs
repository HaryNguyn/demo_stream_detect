// One-file installer and launcher for Vehicle AI (built by build.ps1 -Portable).
//
// The PyInstaller folder is embedded as payload.zip. The first run, and the first run of
// a new version, extracts it to %LOCALAPPDATA%\VehicleAI; later runs start the app at once.
// runtime\ (events database, evidence images, logs) and .env survive an update.
// Written for the C# 5 compiler that ships with .NET Framework 4 (csc.exe).
using System;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;
using System.Windows.Forms;

internal static class Program
{
    private const string Title = "Vehicle AI";
    private const string AppExeName = "VehicleAI.exe";
    private const string VersionFileName = "version.txt";
    private const string PayloadName = "payload.zip";
    private const string StagingName = ".staging";
    // Kept across updates: the user's data and settings.
    private static readonly string[] Preserved = { "runtime", ".env", StagingName };
    private const long SpareBytes = 300L * 1024 * 1024;

    [STAThread]
    private static void Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        bool first;
        using (var mutex = new Mutex(true, "Local\\VehicleAI.Launcher", out first))
        {
            if (!first)
                return; // another launcher is installing or starting the app
            try
            {
                Run(args);
            }
            catch (Exception ex)
            {
                Error(ex.Message);
            }
        }
    }

    private static void Run(string[] args)
    {
        string root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "VehicleAI");
        string appExe = Path.Combine(root, AppExeName);
        string expected = ReadEmbeddedText(VersionFileName);

        if (IsReady(root, appExe, expected))
        {
            Launch(appExe, args, root);
            return;
        }
        if (IsRunning(root))
        {
            Error("Vehicle AI bản cũ đang chạy. Hãy đóng cửa sổ Vehicle AI rồi mở lại để cập nhật.");
            return;
        }

        Exception failure = null;
        using (var form = new ExtractForm(File.Exists(appExe)))
        {
            form.Shown += delegate
            {
                ThreadPool.QueueUserWorkItem(delegate
                {
                    try
                    {
                        Install(root, expected, form);
                    }
                    catch (Exception ex)
                    {
                        failure = ex;
                    }
                    form.BeginInvoke(new Action(form.Close));
                });
            };
            Application.Run(form);
        }
        if (failure != null)
        {
            Error("Không cài đặt được Vehicle AI.\n\n" + failure.Message);
            return;
        }
        CreateShortcut(appExe, root);
        Launch(appExe, args, root);
    }

    private static bool IsReady(string root, string appExe, string expected)
    {
        string versionPath = Path.Combine(root, VersionFileName);
        return File.Exists(appExe) && File.Exists(versionPath)
            && string.Equals(File.ReadAllText(versionPath).Trim(), expected, StringComparison.Ordinal);
    }

    /// <summary>An installed VehicleAI.exe still running would lock the files being replaced.</summary>
    private static bool IsRunning(string root)
    {
        string prefix = Path.GetFullPath(root).TrimEnd('\\') + "\\";
        foreach (Process process in Process.GetProcessesByName("VehicleAI"))
        {
            try
            {
                if (process.MainModule.FileName.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            catch (Exception)
            {
                // A process of another user or architecture: not ours.
            }
        }
        return false;
    }

    /// <summary>
    /// Extract to a staging folder first, then swap it in and write version.txt last: an
    /// interrupted install has no matching version.txt and is simply redone next time.
    /// </summary>
    private static void Install(string root, string expected, ExtractForm form)
    {
        Directory.CreateDirectory(root);
        string staging = Path.Combine(root, StagingName);
        if (Directory.Exists(staging))
            Directory.Delete(staging, true);
        Directory.CreateDirectory(staging);
        string stagingFull = Path.GetFullPath(staging).TrimEnd('\\') + "\\";

        using (Stream zipStream = GetEmbeddedStream(PayloadName))
        using (var zip = new ZipArchive(zipStream, ZipArchiveMode.Read))
        {
            long total = 0;
            foreach (ZipArchiveEntry entry in zip.Entries)
                total += entry.Length;
            long free = new DriveInfo(Path.GetPathRoot(Path.GetFullPath(root))).AvailableFreeSpace;
            if (free < total + SpareBytes)
                throw new IOException(string.Format(
                    "Ổ đĩa không đủ chỗ: cần khoảng {0:N0} MB, còn {1:N0} MB.",
                    (total + SpareBytes) / 1048576, free / 1048576));

            long done = 0;
            foreach (ZipArchiveEntry entry in zip.Entries)
            {
                string outPath = Path.GetFullPath(Path.Combine(staging, entry.FullName.Replace('/', '\\')));
                if (!outPath.StartsWith(stagingFull, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidOperationException("Mục không hợp lệ trong gói: " + entry.FullName);
                if (string.IsNullOrEmpty(entry.Name))
                {
                    Directory.CreateDirectory(outPath);
                    continue;
                }
                Directory.CreateDirectory(Path.GetDirectoryName(outPath));
                entry.ExtractToFile(outPath, true);
                done += entry.Length;
                form.Report(done, total, entry.Name);
            }
        }

        form.Report(-1, 0, "Đang thay bản cũ…");
        File.Delete(Path.Combine(root, VersionFileName));
        foreach (string path in Directory.GetFileSystemEntries(root))
        {
            if (Array.IndexOf(Preserved, Path.GetFileName(path)) >= 0)
                continue;
            if (Directory.Exists(path))
                Directory.Delete(path, true);
            else
                File.Delete(path);
        }
        foreach (string path in Directory.GetFileSystemEntries(staging))
        {
            string target = Path.Combine(root, Path.GetFileName(path));
            if (Array.IndexOf(Preserved, Path.GetFileName(path)) >= 0)
                continue; // never overwrite the user's runtime\ or .env from the package
            if (Directory.Exists(path))
                Directory.Move(path, target);
            else
                File.Move(path, target);
        }
        Directory.Delete(staging, true);
        File.WriteAllText(Path.Combine(root, VersionFileName), expected);
    }

    private static void CreateShortcut(string appExe, string root)
    {
        try
        {
            string link = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), "Vehicle AI.lnk");
            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            object shell = Activator.CreateInstance(shellType);
            object shortcut = shellType.InvokeMember("CreateShortcut", BindingFlags.InvokeMethod, null, shell,
                                                     new object[] { link });
            Type type = shortcut.GetType();
            type.InvokeMember("TargetPath", BindingFlags.SetProperty, null, shortcut, new object[] { appExe });
            type.InvokeMember("WorkingDirectory", BindingFlags.SetProperty, null, shortcut, new object[] { root });
            type.InvokeMember("IconLocation", BindingFlags.SetProperty, null, shortcut, new object[] { appExe + ",0" });
            type.InvokeMember("Save", BindingFlags.InvokeMethod, null, shortcut, null);
        }
        catch (Exception)
        {
            // A missing shortcut does not stop the app; it can always be started from this file.
        }
    }

    private static void Launch(string appExe, string[] args, string root)
    {
        var info = new ProcessStartInfo(appExe);
        info.WorkingDirectory = root;
        info.UseShellExecute = true;
        // A normal console window shows the server log live; closing it stops Vehicle AI.
        // The app opens the browser itself once the server answers.
        info.WindowStyle = ProcessWindowStyle.Normal;
        if (args.Length > 0)
            info.Arguments = QuoteArgs(args);
        Process.Start(info);
    }

    private static string QuoteArgs(string[] args)
    {
        var parts = new string[args.Length];
        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i] ?? "";
            parts[i] = arg.IndexOf(' ') >= 0 || arg.IndexOf('"') >= 0
                ? "\"" + arg.Replace("\"", "\\\"") + "\"" : arg;
        }
        return string.Join(" ", parts);
    }

    private static string ReadEmbeddedText(string name)
    {
        using (Stream stream = GetEmbeddedStream(name))
        using (var reader = new StreamReader(stream))
            return reader.ReadToEnd().Trim();
    }

    private static Stream GetEmbeddedStream(string name)
    {
        Stream stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(name);
        if (stream == null)
            throw new InvalidOperationException("Gói cài đặt bị thiếu " + name + ".");
        return stream;
    }

    private static void Error(string message)
    {
        MessageBox.Show(message, Title, MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}

internal sealed class ExtractForm : Form
{
    private readonly Label label;
    private readonly ProgressBar bar;

    public ExtractForm(bool update)
    {
        Text = "Vehicle AI";
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        ControlBox = false; // closing mid-way would leave a half-written folder
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(440, 110);
        label = new Label();
        label.AutoSize = false;
        label.SetBounds(16, 16, 408, 40);
        label.Text = update ? "Đang cập nhật Vehicle AI…" : "Đang cài đặt Vehicle AI (lần đầu)…";
        bar = new ProgressBar();
        bar.SetBounds(16, 64, 408, 22);
        bar.Maximum = 100;
        Controls.Add(label);
        Controls.Add(bar);
    }

    public void Report(long done, long total, string name)
    {
        if (IsDisposed)
            return;
        BeginInvoke(new Action(delegate
        {
            if (IsDisposed)
                return;
            if (done < 0)
            {
                bar.Value = 100;
                label.Text = name;
                return;
            }
            int percent = total <= 0 ? 0 : (int)Math.Min(100, done * 100 / total);
            bar.Value = percent;
            label.Text = "Đang giải nén " + percent + "%\n" + name;
        }));
    }
}
