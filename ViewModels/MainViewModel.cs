using System.Collections.ObjectModel;

using System.ComponentModel;

using System.IO;

using System.Linq;

using System.Text.Json;

using System.Threading.Tasks;

using System.Windows.Media.Imaging;

using Classifier.ML;

using Classifier.Utils;


namespace Classifier.ViewModels

{

    public class MainViewModel : INotifyPropertyChanged

    {

        public RelayCommand ImportDatasetCommand { get; }

        public RelayCommand ClearDatasetCommand { get; }

        public RelayCommand TrainCommand { get; }

        public RelayCommand SaveModelCommand { get; }

        public RelayCommand LoadModelCommand { get; }

        public RelayCommand PickImageCommand { get; }

        public RelayCommand PredictCommand { get; }



        public ObservableCollection<string> Log { get; } = new ObservableCollection<string>();

        public ObservableCollection<KeyValuePair<string, int>> LabelCounts { get; } = new ObservableCollection<KeyValuePair<string, int>>();



        private BitmapImage selectedImage;

        public BitmapImage SelectedImage { get => selectedImage; set { selectedImage = value; OnPropertyChanged(nameof(SelectedImage)); } }



        private string prediction = "-";

        public string Prediction { get => prediction; set { prediction = value; OnPropertyChanged(nameof(Prediction)); } }



        private string lastAccuracy = "-";

        public string LastAccuracy { get => lastAccuracy; set { lastAccuracy = value; OnPropertyChanged(nameof(LastAccuracy)); } }



        public int KNeighbors { get; set; } = 5;

        public int Resize { get; set; } = 64;



        FeatureExtractor extractor;

        KnnClassifier knn = new KnnClassifier();



        List<(string path, string label)> dataset = new List<(string path, string label)>();

        string lastPickedImagePath = null;


        public MainViewModel()

        {

            ImportDatasetCommand = new RelayCommand(_ => ImportDataset());

            ClearDatasetCommand = new RelayCommand(_ => { dataset.Clear(); UpdateLabelCounts(); LogAdd("Dataset cleared."); });

            TrainCommand = new RelayCommand(async _ => await TrainAsync());

            SaveModelCommand = new RelayCommand(_ => SaveModel());

            LoadModelCommand = new RelayCommand(_ => LoadModel());

            PickImageCommand = new RelayCommand(_ => PickImage());

            PredictCommand = new RelayCommand(_ => Predict());



            extractor = new FeatureExtractor(Resize, Resize, histBins: 16);

        }



        void LogAdd(string msg) => System.Windows.Application.Current.Dispatcher.Invoke(() => Log.Insert(0, $"[{DateTime.Now:HH:mm}] {msg}"));



        void ImportDataset()

        {

            var dlg = new FolderBrowserDialog();

            var res = dlg.ShowDialog();


            if (res != DialogResult.OK)

            {

                return;

            }


            var folder = dlg.SelectedPath;

            dataset.Clear();


            foreach (var dir in Directory.GetDirectories(folder))

            {

                var label = Path.GetFileName(dir);

                var files = Directory.GetFiles(dir).Where(f => IsImageFile(f));

                foreach (var f in files)

                {

                    dataset.Add((f, label));

                }

            }


            UpdateLabelCounts();

            LogAdd($"Imported dataset from: {folder} ({dataset.Count} images)");

        }



        void UpdateLabelCounts()

        {

            System.Windows.Application.Current.Dispatcher.Invoke(() => {

                LabelCounts.Clear();

                foreach (var g in dataset.GroupBy(x => x.label))

                {

                    LabelCounts.Add(new KeyValuePair<string, int>(g.Key, g.Count()));

                }

            });

        }


        bool IsImageFile(string path)

        {

            var ext = Path.GetExtension(path).ToLowerInvariant();

            return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp";

        }


        async Task TrainAsync()

        {

            if (dataset.Count == 0)

            {

                LogAdd("No dataset loaded.");

                return;

            }


            LogAdd("Starting feature extraction...");

            extractor = new FeatureExtractor(Resize, Resize, histBins: 16);

            var samples = new List<DataSample>();

            int idx = 0;


            await Task.Run(() => {

                foreach (var (path, label) in dataset)

                {

                    try

                    {

                        var feats = extractor.ExtractFeatures(path);

                        samples.Add(new DataSample { Features = feats, Label = label });

                    }

                    catch (Exception ex)

                    {

                        LogAdd($"Error processing {path}: {ex.Message}");

                    }

                    idx++;

                    if (idx % 50 == 0)

                    {

                        LogAdd($"Processed {idx}/{dataset.Count}");

                    }

                }

            });



            var rnd = new Random(0);

            var shuffled = samples.OrderBy(x => rnd.Next()).ToList();

            int cut = (int)(shuffled.Count * 0.8);

            var train = shuffled.Take(cut).ToList();

            var val = shuffled.Skip(cut).ToList();



            knn.Train(train);

            LogAdd($"Trained on {train.Count} samples.");



            int correct = 0;

            foreach (var s in val)

            {

                var p = knn.Predict(s.Features, k: KNeighbors);


                if (p == s.Label)

                {

                    correct++;

                }

            }


            var acc = val.Count > 0 ? (double)correct / val.Count : 0.0;

            LastAccuracy = acc.ToString("P2");

            LogAdd($"Validation accuracy: {LastAccuracy} ({correct}/{val.Count})");

        }

        void SaveModel()

        {

            var dlg = new SaveFileDialog { Filter = "JSON model|*.json", FileName = "model.json" };


            if (dlg.ShowDialog() != DialogResult.OK)

            {

                return;

            }



            var path = dlg.FileName;

            var model = new SavedModel { Samples = knn.GetSamples() };

            var opts = new JsonSerializerOptions { WriteIndented = true };

            File.WriteAllText(path, JsonSerializer.Serialize(model, opts));

            LogAdd($"Model saved to {path}");

        }



        void LoadModel()

        {

            var dlg = new OpenFileDialog { Filter = "JSON model|*.json" };

            if (dlg.ShowDialog() != DialogResult.OK)

            {

                return;

            }


            var path = dlg.FileName;

            var json = File.ReadAllText(path);

            var model = JsonSerializer.Deserialize<SavedModel>(json);

            knn.LoadSamples(model.Samples);

            LogAdd($"Model loaded from {path} ({model.Samples?.Count ?? 0} samples)");

        }



        void PickImage()

        {

            var dlg = new OpenFileDialog { Filter = "Images|*.jpg;*.jpeg;*.png;*.bmp" };

            if (dlg.ShowDialog() != DialogResult.OK)

            {

                return;

            }


            lastPickedImagePath = dlg.FileName;

            SelectedImage = new BitmapImage(new Uri(dlg.FileName));

            LogAdd($"Picked image: {dlg.FileName}");

        }



        void Predict()

        {

            if (lastPickedImagePath == null)

            {

                LogAdd("No image picked.");

                return;

            }


            try

            {

                var feats = extractor.ExtractFeatures(lastPickedImagePath);

                var p = knn.Predict(feats, k: KNeighbors);

                Prediction = p;

                LogAdd($"Prediction: {p}");

            }

            catch (Exception ex)

            {

                LogAdd($"Predict error: {ex.Message}");

            }

        }


        public event PropertyChangedEventHandler PropertyChanged;

        void OnPropertyChanged(string name) => PropertyChanged?.Invoke(this, new PropertyChangedEventArgs(name));

    }

}